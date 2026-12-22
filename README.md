# Lender or Borrower? Charge-offs on 11.3 million PPP loans

This is the code behind my working paper:

> Mahmud, D. (2027). *Lender or Borrower? Charge-Offs on 11.3 Million Paycheck Protection Program Loans.* Working paper.

I will add the SSRN link here once the paper is posted.

Some lenders in the US Paycheck Protection Program (PPP) had a quarter of their loans charged off, while others had almost none. I ask whether that gap comes from the lenders or from the people who borrowed from them. To find out, I follow 448,038 borrowers who took two loans from two different lenders.

## What I found

- **About a third of the gap follows the lender; the rest follows the borrower.** Comparing different borrowers, a lender whose other customers fail 10 percentage points more often goes with a failure rate 4.1 points higher. For the same borrower at two lenders, the difference is 1.4 points. Where the first lender had stopped lending, so the borrower had to switch, the lender's part is somewhat over half.
- **The March 2021 rule did not bring more failures per loan.** Letting self-employed borrowers apply on gross income raised loan sizes, and applications surged. Their failure rate did not rise relative to small companies at the same lender in the same week. The two groups were already drifting apart, so I do not claim the rule lowered failure.
- **Charge-offs arrive late.** Of the 298,666 loans still running in September 2023, 114,107 had been charged off a year later. The two data releases rank lenders differently.

## What is in this repository

| File or folder | What it is |
| --- | --- |
| `ppp_chargeoff_extended.py` | Tables 1, 2, 4, 5 and 6, and the data for Figure 3 |
| `ppp_chargeoff_lenders.py` | Rates for every lender (Figure 1, Table A1), the 2020 to 2021 split and the logit model |
| `ppp_chargeoff_mechanisms.py` | Lender risk measured on other borrowers, lender traits, busy weeks, whether a lender's 2020 record predicts 2021, and extra checks on the rule |
| `ppp_chargeoff_same_borrower.py` | The same borrower at two lenders: Table 3 and Figure 2 |
| `make_figures.py` | Draws the three figures from `results/`. It does not need the SBA data |
| `make_test_data.py`, `make_test_data_two_loans.py` | Made-up loans with known effects, to check that the code finds them |
| `results/` | Output of the run reported in the paper (September 2024 release) |
| `results_2023_release/` | The main output on the September 2023 release, used as a check |
| `figures/` | The three figures |
| `archive/` | My earlier version of the analysis (December 2026), which used the 2023 release and asked a different question |

Three notes on `results/`:

- `lpm_rob_later_release.csv` holds the model on the *other* release passed as `--data2`, which here is September 2023.
- `lender_rates.csv` is rounded to five decimals. Two large files that the scripts also write, `lender_traits.csv` and `lender_risk_other_borrowers.csv`, are left out.
- The `two_loans` block in `mechanism_results.json` is a first version that treats two location numbers of one bank as two lenders. The paper uses `movers_results.json`, which compares lender names.

## The data

I use the SBA's public PPP loan-level data: 13 CSV files per release, too large for GitHub. Download them from https://data.sba.gov/dataset/ppp-foia into one folder. The site offers the 30 September 2024 release, with file names ending in `240930`. I also used the 30 September 2023 release (`230930`), which the site no longer offers.

## How to run it

```
pip install -r requirements.txt
python ppp_chargeoff_extended.py      --data DATA_2024 --data2 DATA_2023 --out results --work work
python ppp_chargeoff_lenders.py       --out results --work work --steps 9,11
python ppp_chargeoff_mechanisms.py    --data DATA_2024 --out results --work work
python ppp_chargeoff_same_borrower.py --data DATA_2024 --out results --work work
python ppp_chargeoff_same_borrower.py --data DATA_2024 --out results --work work --unpaid
python make_figures.py
```

Run them in this order, because each script uses files the earlier ones write. Without the 2023 files, leave out `--data2`. The run with `--unpaid` repeats the same-borrower test with loans still running counted as unpaid.

You need about 50 GB of memory for the full data. I ran everything in Google Colab (High-RAM) on 22 December 2026 with Python 3.13.

To try the code without the real data:

```
python make_test_data.py
python make_test_data_two_loans.py
python ppp_chargeoff_extended.py --data test_data_two_loans --out test_out --work test_work --steps 1,2,3
```

## Use of AI tools

Claude (Anthropic) and ChatGPT (OpenAI) helped me write and review the code, and suggested and ran some of the tests under my direction. I am responsible for the analysis and for any errors.

## Licence

MIT
