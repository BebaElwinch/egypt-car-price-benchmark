# Dubizzle Egypt car listings

I web-scraped 4,116 car ads on Dubizzle Egypt. The outcome is the advertised asking price in Egyptian pounds. The source snapshot contains no verified transaction price. These materials describe a single marketplace, with no sponsorship or platform affiliation.

## Which file should I use?

| File | Rows | Use |
|---|---:|---|
| [listings.csv](listings.csv) | 4,116 | Source snapshot for a new train/test split. Original row order, 13 fields and the original missing cells. |
| [clean_listings.csv](clean_listings.csv) | 4,104 | Final development-fitted model table for the recorded primary split, with a row key, 13 features and one target. |
| [row_audit.csv](../results/row_audit.csv) | 4,116 | One entry per original row. Includes cleaned payment label before imputation, missing flag, partition and final label. Duplicate rows have no final label. |
| [split.csv](../results/split.csv) | 4,104 | Original row key, profile group and train, validation or test partition. |
| [payment_counts.csv](../results/payment_counts.csv) | 5 | Four observed payment categories plus a missing category, with before and after totals. |

The repository snapshot omits listing URLs, ad version, air conditioning, interior, number of doors and governorate. Duplicate detection matches all 13 retained source fields, including asking price and the scraped city field. This field contains relative posting times and is discarded after the duplicate check. The first matching row stays. The 12 removed records can have distinct ad URLs. Duplicate status refers to equality of the selected fields.

## Payment decisions

The first line of the payment value is stripped of whitespace. All observed categories remain distinct, including Exchange and Cash or Installment. Missing options receive the training mode, which is Cash in the reference split.

| Payment label | After removing duplicates | After imputation |
|---|---:|---:|
| Cash | 2,534 | 3,430 |
| Cash or Installment | 642 | 642 |
| Exchange | 17 | 17 |
| Installments | 15 | 15 |
| Missing | 896 | 0 |
| **Total** | **4,104** | **4,104** |

Of 901 source listings with no payment details, five matched duplicate records. The retained 896 were divided between 609 inner training, 115 validation and 172 test rows. **Only 2,534 retained listings explicitly reported cash.** Use the row audit when analyzing seller behavior.

## Model table

| Field | Definition |
|---|---|
| row | Original zero-based position in listings.csv. Excluded from models. |
| brand, model | Vehicle make and model name |
| transmission, fuel_type, condition | Transmission, power source and used or new condition |
| body_type, color, payment_options | Parsed body style, paint color and payment arrangement |
| car_age_log | Natural log of one plus 2027 minus model year, following the supplied study |
| kilometers | Odometer reading after flagging used cars below 1,000 km and replacing missing or flagged values with the training median |
| engine_capacity_cc_sqrt | Square root of displacement after setting electric cars to zero, flagging non-electric values below 600 cc and filling from the training median |
| engine_missing, mileage_missing | One if missing or flagged immediately before median imputation, zero otherwise |
| price_egp | Target asking price in EGP. The model is fitted to log1p of this value. |

Two missing body types and 63 missing colors receive training modes. The leading body category is extracted from appended text. Blue- Navy Blue becomes Blue. The source rules flag 144 used vehicles with low mileage and eight non-electric vehicles with low displacement. These are assumptions. A flagged value may be genuine. The 1,550 engine and 145 mileage gaps are filled after partitioning. The two primary engine medians are 1,600 cc and both mileage medians are 76,000 km. [All fitted values](../results/medians.json) are saved separately by fold.

For the diagnostic CatBoost model, select the ordered features in [environment.json](../results/environment.json). Remove row and price_egp. Apply numpy.expm1 to log-price predictions, then floor at zero. Begin every new split or cross-validation run from listings.csv to relearn preprocessing within the fold.
