from pathlib import Path

import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler


DATA_FILE = Path(__file__).with_name("products.csv")


class ProductRecommender:
    """Recomienda productos cercanos según su categoría, precio y valoración."""

    def __init__(self, data_file: Path = DATA_FILE) -> None:
        # Cargar productos y revisar que existan las columnas necesarias.
        self.products = pd.read_csv(data_file)
        required_columns = {"product", "category", "price", "rating"}
        missing_columns = required_columns.difference(self.products.columns)
        if missing_columns:
            raise ValueError(
                f"Faltan columnas en el conjunto de datos: {', '.join(sorted(missing_columns))}"
            )
        if self.products.empty:
            raise ValueError("El conjunto de datos no contiene productos.")

        # Convertir la categoría a valores numéricos y normalizar las características.
        category_features = pd.get_dummies(self.products["category"], dtype=float)
        numeric_features = self.products[["price", "rating"]].astype(float)
        features = pd.concat([category_features, numeric_features], axis=1)
        self.scaler = StandardScaler()
        self.features = self.scaler.fit_transform(features)

        # Entrenar el clasificador usando la categoría como etiqueta.
        self.model = KNeighborsClassifier(n_neighbors=min(3, len(self.products)))
        self.model.fit(self.features, self.products["category"])

    def recommend(self, product_name: str, count: int = 3) -> pd.DataFrame:
        """Devuelve hasta `count` productos similares al producto indicado."""
        if count < 1:
            raise ValueError("La cantidad de recomendaciones debe ser mayor que cero.")

        matches = self.products.index[
            self.products["product"].str.casefold() == product_name.strip().casefold()
        ].tolist()
        if not matches:
            raise ValueError(f"No se encontró el producto '{product_name}'.")

        product_index = matches[0]
        neighbor_count = min(count + 1, len(self.products))
        distances, indices = self.model.kneighbors(
            self.features[product_index].reshape(1, -1),
            n_neighbors=neighbor_count,
        )

        # Omitir el producto consultado y devolver los vecinos más cercanos.
        recommendations = []
        for distance, index in zip(distances[0], indices[0]):
            if index != product_index:
                recommendations.append((index, distance))
            if len(recommendations) == count:
                break

        result = self.products.iloc[[index for index, _ in recommendations]].copy()
        result["similarity_distance"] = [distance for _, distance in recommendations]
        return result.reset_index(drop=True)


def main() -> None:
    recommender = ProductRecommender()
    print("Productos disponibles:")
    for product in recommender.products["product"]:
        print(f"- {product}")

    product_name = input("\nEscribe el nombre del producto que te interesa: ")
    try:
        recommendations = recommender.recommend(product_name)
    except ValueError as error:
        print(error)
        return
    if recommendations.empty:
        print("No hay otros productos para recomendar.")
        return

    print("\nProductos similares:")
    for _, product in recommendations.iterrows():
        print(
            f"- {product['product']} "
            f"(categoría: {product['category']}, precio: ${product['price']:.2f})"
        )


if __name__ == "__main__":
    main()