> **Archived.** This is an earlier version of the analysis, from December 2026. It used the September 2023 release and asked which loans were charged off. The current paper and code are in the [main folder](../README.md).

# Default on Forgivable Loans: code and results

This repository holds the code and output tables for my working paper:

> Mahmud, D. (2027). *Default on Forgivable Loans: What Predicted Charge-Offs Among 11.2 Million Paycheck Protection Program Loans?* Working paper.

I will add the SSRN link here once the paper is posted.

The paper grows out of my MSc dissertation in Financial Technology at Coventry University (2024). When I went back to the same data, I found two errors in my original analysis: I had mislabelled the outcome, and I had tested my models on duplicated observations. I rebuilt the analysis from scratch. Everything in the paper comes from the code in this repository.

## The question

The Paycheck Protection Program (PPP) lent about US$800 billion to small businesses in 2020 and 2021, and most of the loans were later forgiven. I study the loans that were not. My question is: **which characteristics, known when a loan was made, predicted that it would be charged off rather than repaid?**

## What I found

- Of the 11,169,633 resolved loans in the SBA's September 2023 release, 562,807 (5.0%) were charged off.
- Legal form matters far more than loan size. Self-employed borrowers were charged off at 12.5%, independent contractors at 9.7% and sole proprietors at 8.1%, against 1.6% for corporations. Once legal form, lender, state and timing are held constant, loan size has no association with charge-off.
- Lenders classed as FinTech by Griffin, Kruger and Mahajan (2023) made 28% of resolved loans but 67% of charge-offs. After controls, their odds ratio is 2.2.
- Loans of exactly $20,833, the largest loan a self-employed borrower without employees could get, were 11% of resolved loans and 29% of charge-offs.
- Using only information available at application, a gradient-boosting model reaches an ROC AUC of 0.865 and places 52% of charge-offs in its riskiest tenth of loans. Trained on 2020 loans and tested on 2021 loans, its AUC falls to 0.76.

## What is in this repository

| File or folder | What it is |
| --- | --- |
| `ppp_chargeoff_analysis.py` | The analysis. It produces every table and figure in the paper. |
| `results/` | The output of the run reported in the paper (16 December 2026), including the run log. |
| `dissertation_final_code_reconstructed.py` | My dissertation's final code, rebuilt from my drafts. It reproduces the old numbers, errors included, for comparison only. |
| `results_reconstructed/` | The output of that reconstruction. |
| `requirements.txt` | The Python packages needed. |

## The data

I use the SBA's public PPP loan-level data (FOIA release of 30 September 2023): 13 CSV files, 4.7 GB in total, 11,468,299 loans.

- `public_150k_plus_230930.csv`
- `public_up_to_150k_1_230930.csv` to `public_up_to_150k_12_230930.csv`

The files are not included here because they are too large for GitHub. They come from https://data.sba.gov/dataset/ppp-foia.

**Note:** the SBA site now offers the 30 September 2024 release instead. The script reads either release, but the numbers will differ from the paper. In the 2024 release, about 130,000 more loans are resolved and 643,039 are charged off (5.7% of resolved loans).

## How to run it

You need Python 3.10 or later. An ordinary laptop with 8 GB of RAM is enough, because the script reads the files in chunks.

```
pip install -r requirements.txt
python ppp_chargeoff_analysis.py --data <folder with the 13 CSV files> --out results --cache cache --sample 0.10 --replicate
```

- `--cache cache` saves each file once it has been read, so a stopped run carries on where it left off.
- `--sample 0.10` fits the models on a 10% sample, drawn with a fixed seed (42). The descriptive tables always use every loan.
- `--replicate` adds the comparison with my dissertation's evaluation design (Table 7).
- `--read-only` writes the descriptive tables and skips the models.

The run log should report 11,468,299 loans read. If it shows fewer, a file is missing or was cut short.

I ran the version reported in the paper in Google Colab on 16 December 2026, with Python 3.13, pandas 2.2, NumPy 2.4, scikit-learn 1.6 and statsmodels 0.15.

## Where each output appears in the paper

| Output in `results/` | In the paper |
| --- | --- |
| `table_status_by_forgiveness.csv` | Table 1 |
| `summary.json` | Table 2 (sample), Table 6 (prediction models), Table 7 (earlier design) |
| `table_rates_by_size_band.csv`, `table_rates_by_business_type.csv`, `figure_chargeoff_rates.png` | Table 3, Figure 1 |
| `table_rates_by_lender.csv`, `table_rates_by_year.csv`, `table_rates_by_draw.csv` | Section 6.2, Table 4 |
| `table_rates_by_fintech.csv`, `table_rates_by_fintech_ext.csv`, `table_fintech_lenders.csv` | Section 6.2, Appendix A |
| `table_rates_by_cap_20833.csv` | Section 6.3 |
| `table_rates_by_state.csv`, `table_rates_by_race.csv` | Section 6.4 |
| `table_logit_odds_ratios.csv`, `table_logit_odds_ratios_extended_fintech.csv` | Table 5 |
| `figure_roc_pr.png` | Figure 2 |

## The FinTech classification

The `FINTECH` list at the top of the script follows the classification in Griffin, Kruger and Mahajan (2023, *Journal of Finance* 78(3), 1777–1827), as given in the August 2021 version of their appendix, and is matched on lender names. `FINTECH_EXTRA` adds four lenders with FinTech links that their classification does not count as FinTech: Customers Bank, Lendistry, Leader Bank and Bluevine. The extended results (odds ratio 4.5) use both lists. `table_fintech_lenders.csv` shows every lender name that matched.

## My dissertation's numbers

`dissertation_final_code_reconstructed.py` rebuilds the code behind chapter 4 of my dissertation, because the original notebook was not saved. It reproduces that analysis as it was run, including its two errors:

1. It treated "Paid in Full" against "Charged Off" as forgiven against not forgiven, and it silently dropped the 298,666 loans still running (the SBA's "Exemption 4").
2. It upsampled the minority class before splitting the data into training and test sets. About half of the test rows were copies of training rows, so the reported accuracy of 70.4% was not a real out-of-sample result.

```
python dissertation_final_code_reconstructed.py --data <folder with the 13 CSV files> --out results_reconstructed --cache slim.pkl --fraction 0.03
```

On a 3% sample, it gives a logistic regression accuracy of 0.707 against the 0.704 I reported. Please do not use these numbers; they are here only so that the old results can be traced. Appendix B of the paper explains what changes once both errors are corrected.

## How this work was done

AI assistants (Anthropic's Claude and OpenAI's ChatGPT) helped me rebuild and review the analysis code, ran it under my direction, and helped draft and edit the paper and this README. I reviewed the code and the results and take responsibility for them.

## Citation

> Mahmud, D. (2027). *Default on Forgivable Loans: What Predicted Charge-Offs Among 11.2 Million Paycheck Protection Program Loans?* Working paper.

## Licence

The code is released under the MIT License (see `LICENSE`). The output tables are derived from public SBA data.

## Contact

If you find a problem or have a question, please open an issue on this repository.
