# Lender or Borrower? Charge-offs on 11.3 million PPP loans

This is the code behind my working paper:

> Mahmud, D. (2027). *Lender or Borrower? Charge-Offs on 11.3 Million Paycheck Protection Program Loans.* Working paper.

I will add the SSRN link here once the paper is posted.

Some lenders in the US Paycheck Protection Program (PPP) had a quarter of their loans charged off, while others had almost none. I ask whether that gap comes from the lenders or from the people who borrowed from them. To find out, I follow 448,038 borrowers who took two loans from two different lenders.

## What I found

- **Most of the gap is customer mix.** The same borrower failed 1.4 percentage points more often at a lender whose other customers failed 10 points more often. That is a third of the 4.1-point difference between such borrowers at different lenders (95% interval 12% to 65%). Estimating each lender's effect directly gives a smaller part among two-loan borrowers: about 15% of the gap between the riskiest and safest quarters of lending, and close to none of the gap between the ten lenders with the most charge-offs and the rest.
- **Customer mix is not the borrowers' fault alone.** Every borrower in this comparison was accepted by both lenders. If a lender let in people others would refuse, that counts as customer mix here, and the data hold no refused applications.
- **Failure did not jump after the March 2021 rule, but I cannot say what the rule caused.** Once self-employed borrowers could apply on gross income, their loans got larger and applications surged. Their failure rate did not rise relative to small companies at the same lender in the same week. The two groups were already moving apart.
- **Charge-offs arrive late.** Of the 298,666 loans still running in September 2023, 114,107 had been charged off a year later. The two data releases rank lenders differently.

## What is in this repository

| File or folder | What it is |
| --- | --- |
| `ppp_chargeoff_extended.py` | Tables 1, 2 and A9, and the loan counts in Figure 3 |
| `ppp_chargeoff_lenders.py` | Rates for every lender (Figure 1, Table A1), the 2020 to 2021 split and the logit model |
| `ppp_chargeoff_mechanisms.py` | Lender traits, busy weeks and whether a lender's 2020 record predicts 2021 (Table A8) |
| `ppp_chargeoff_same_borrower.py` | First version of the test on borrowers with two lenders |
| `ppp_chargeoff_revision.py` | The main results on borrowers with two lenders: sample flow, slopes with standard errors that allow for shared lenders, tests of the design, dollar losses, the March 2021 rule and prediction (Tables 3, 4, 6, 7, A2 to A7 and A10) |
| `ppp_chargeoff_groups.py` | Each lender's own effect and the lender's part of the gap between groups of lenders (Table 5, Figure 2b) |
| `ppp_chargeoff_additions.py` | The last checks: the FinTech gap with a later version of the FinTech list, the two ways to compute the standard errors, and the design tests for each group of movers (parts of Tables A2, A3, A6, A8 and A9) |
| `make_figures.py` | Draws the three figures from `results/`. It does not need the SBA data |
| `make_test_data.py`, `make_test_data_two_loans.py`, `make_test_data_sorting.py` | Made-up loans with known effects, to check that the code finds them |
| `results/` | Output of the runs reported in the paper (September 2024 release). `paper_tables/` holds every table in the paper as a CSV file |
| `results_2023_release/` | The main output on the September 2023 release, used as a check |
| `figures/` | The three figures |
| `archive/` | My earlier version of the analysis (December 2026), which used the 2023 release and asked a different question |

Six notes on `results/`:

- `lpm_rob_later_release.csv` holds the model on the *other* release passed as `--data2`, which here is September 2023.
- `lender_rates.csv` is rounded to five decimals. Two large files that the scripts also write, `lender_traits.csv` and `lender_risk_other_borrowers.csv`, are left out.
- The `two_loans` block in `mechanism_results.json` is a first version that treats two location numbers of one bank as two lenders. The paper compares lender names.
- `revision_results.json`, `groups_results.json` and `additions_results.json` hold the full output behind Tables 3 to 7 and most of the appendix. They come from a full rerun of these steps on 24 December 2026, which gave the same figures as the first run. `sample_flow.csv` and `groups_compared.csv` hold Tables A2 and 3.
- Files that start with `lpm_added_` belong to `ppp_chargeoff_additions.py`.
- `resource_log.json` lists the machine, the time and the peak memory of each step in that rerun.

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
python ppp_chargeoff_revision.py      --data DATA_2024 --out results --work work
python ppp_chargeoff_groups.py        --data DATA_2024 --out results --work work
python ppp_chargeoff_additions.py     --out results --work work
python make_figures.py
```

Run them in this order, because each script uses files the earlier ones write. Without the 2023 files, leave out `--data2`. The run with `--unpaid` repeats the same-borrower test with loans still running counted as unpaid.

You need about 50 GB of memory for the full data. I ran everything in Google Colab (High-RAM) on 22 to 24 December 2026 with Python 3.13. The rerun on the last day peaked at 39 GB and took 37 minutes.

To try the code without the real data:

```
python make_test_data.py
python make_test_data_two_loans.py
python ppp_chargeoff_extended.py --data test_data_two_loans --out test_out --work test_work --steps 1,2,3
```

## Use of AI tools

Claude (Anthropic) and ChatGPT (OpenAI) helped me write and review the code, and suggested and ran some of the tests under my direction. AI-simulated reviews of earlier drafts prompted several checks and corrections. I am responsible for the analysis and for any errors.

## Licence

MIT
