# Data

This directory holds the raw NASA C-MAPSS dataset files. They are excluded from version control (see `.gitignore`).

## Download

1. Go to the [NASA Prognostics Center of Excellence Data Repository](https://ti.arc.nasa.gov/tech/dash/groups/pcoe/prognostic-data-repository/).
2. Find the **Turbofan Engine Degradation Simulation Data Set** (C-MAPSS).
3. Download and extract the archive.

## Expected Layout

```
data/
└── CMAPSS/
    ├── train_FD001.txt
    ├── train_FD002.txt
    ├── train_FD003.txt
    ├── train_FD004.txt
    ├── test_FD001.txt
    ├── test_FD002.txt
    ├── test_FD003.txt
    ├── test_FD004.txt
    ├── RUL_FD001.txt
    ├── RUL_FD002.txt
    ├── RUL_FD003.txt
    └── RUL_FD004.txt
```

The path `data/CMAPSS` is the default configured in `configs/config.yaml`.
