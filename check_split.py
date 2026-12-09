# Patikrinkite padalijimą prieš darbą.
import pandas as pd

from common import check_versions, load_split
from config import CLASS_COLUMN, CLASSES, EXPECTED_OBJECTS, EXPECTED_TEST_COUNTS, N_FOLDS


def main():
    check_versions()
    data = load_split()  # Sutikrina duomenis ir padalijimą
    assert len(data) == EXPECTED_OBJECTS, f"Eilučių: {len(data)}"

    places = data.groupby("pacientas")[["imtis", "cv_dalis"]].nunique()
    assert (places == 1).all().all(), "Kai kurie pacientai yra keliose imtyse ar dalyse"

    train = data[data["imtis"] == "mokymo"]
    test = data[data["imtis"] == "testavimo"]
    assert (test["cv_dalis"] == -1).all(), "Testo dūžiai negali turėti CV dalies"
    assert set(train["cv_dalis"]) == set(range(N_FOLDS)), "Netinkami CV dalių numeriai"

    test_counts = test[CLASS_COLUMN].value_counts().reindex(CLASSES, fill_value=0)
    assert test_counts.to_dict() == EXPECTED_TEST_COUNTS, f"Testo klasės: {test_counts.to_dict()}"

    fold_counts = (pd.crosstab(train["cv_dalis"], train[CLASS_COLUMN])
                   .reindex(columns=CLASSES, fill_value=0))
    assert (fold_counts > 0).all().all(), "Kurioje nors CV dalyje trūksta klasės"

    print(f"Mokymo imtis: {len(train)} dūžių, {train['pacientas'].nunique()} pacientai")
    print(f"Testavimo imtis: {len(test)} dūžių, {test['pacientas'].nunique()} pacientai: "
          f"{sorted(test['pacientas'].unique())}")
    print("\nTestavimo imties klasės:", test_counts.to_dict())
    print("\nCV dalių sudėtis (dūžiai):")
    print(fold_counts.assign(viso=fold_counts.sum(axis=1)).to_string())
    for k in range(N_FOLDS):
        patients = sorted(train.loc[train["cv_dalis"] == k, "pacientas"].unique())
        print(f"  {k} dalies pacientai: {', '.join(patients)}")
    print("\nPadalijimas tvarkingas.")


if __name__ == "__main__":
    main()
