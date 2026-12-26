"""Does the choice of scaling change the scores? Same 3,000 images, two scalers."""
import warnings

import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from benchmark import METHODS, ROOT
from data import mnist_sample
from metrics import continuity, trustworthiness


def main():
    warnings.filterwarnings("ignore")
    pixels, _ = mnist_sample(3000)
    rows = []
    for label, scaler in [("min-max", MinMaxScaler()), ("standard", StandardScaler())]:
        x = scaler.fit_transform(pixels)
        for name in ["PCA", "t-SNE", "UMAP"]:
            low = METHODS[name](x)
            rows.append({"scaling": label, "method": name,
                         "trustworthiness": round(trustworthiness(x, low), 4),
                         "continuity": round(continuity(x, low), 4)})
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results" / "scaling_check.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
