
![Banner](images/adobe-devcraft.png)

This repository contains the code for Adobe DevCraft 2025. The project is structured into several parts that together compute click-through rates (CTR), base bid values, and final bidding prices for a DSP setting.

## Project Structure

- **ctr/**: Contains the files related to computing click-through rate figures.
  - `data.py` : Script for data loading and preprocessing.
  - `main.py` : Script to train the CTR prediction model (OPNN).
  - `predictions.py`: Script to generate click-through rate predictions.
  
- **bidstrat/utils/**: Contains utility scripts for bid strategy.
  - `lin.py`: Computes the initial base bid and average predicted CTR (pCTR) values.
  
- **bidstrat/**: Contains strategy scripts.
  - `strategy.py`: Uses the previous outputs to compute the bidding price values using the RL approach known as FAB (Feedback-Aware Bidding).

## Data Structure
The data used in this project is stored in the `data` folder. The data is organized as:

```
data/
└─ ipinyou/
   ├── 1458/
   │   ├── train.log.txt
   │   ├── train.yzx.txt
   │   ├── test.log.txt
   │   ├── test.yzx.txt
   │   └── featindex.txt
   └── 3358/
       └── ...
```

## How to Run

### Pre-requisites
- Python 3.9
- Required Python packages (can be installed using `pip`):
    - numpy
    - pandas
    - scikit-learn
    - tqdm
    - torch
    - argparse


### Procedure
Follow these steps to run the code:

0. **Installing Dependencies**

   Install the required Python packages using pip:
   ```bash
   pip install -r requirements.txt
   ```

1. **Compute Click-Through Rate (CTR)**

   First, run the code in the `ctr` folder in the following order:
   
   - Run the data processing file:
     
     `python ctr/data.py`
     
   - Run the main routine for model training:
     
     `python ctr/main.py`
     
   - Run the predictions script to generate CTR figures:
     
     `python ctr/predictions.py`
     
2. **Compute Base Bid and pCTR Values**

   Next, execute the `lin.py` script in the `bidstrat/utils` folder to compute the initial base bid and average pCTR values:
   ```bash
   python bidstrat/utils/lin.py
   ```
3. **Compute Bidding Prices**

    Finally, run the `strategy.py` script in the `bidstrat` folder to compute the bidding price values:
    ```bash
    python bidstrat/strategy.py
    ```


