TARGET_COL = "Machine failure"

DROP_COLS = [
    "UDI",
    "Product ID",
    "TWF","HDF","PWF","OSF","RNF"  # failure subtypes -> leakage for target
]

CAT_COLS = ["Type"]

NUM_COLS = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
