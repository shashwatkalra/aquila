# aquila

## Install

    pip install -r requirements.txt

## Run

    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    python run_plant.py
    python run_unknown.py
    python run_known.py
    python run_grid.py
    python run_robust.py
    python make_numbers.py
    python make_figures.py
