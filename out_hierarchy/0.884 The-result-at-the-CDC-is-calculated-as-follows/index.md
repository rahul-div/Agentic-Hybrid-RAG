## 0.884 The result at the CDC is calculated as follows:

<!-- image -->

Note : The calculations for Hist are for one-time bucket.

Invalid conditions for Sourcing Eff and Disc are as follows:

| 1/1/1970   | 1/1/2010     | 1/1/2020   |
|------------|--------------|------------|
| Eff        | OHPost/ Disc |            |
| OHPost     | Eff          | Disc       |
| Disc       | OHPost       | Eff        |
| Eff        | Disc         | OHPost     |

Consider a sample network with a Distribution Centre (DC), two stores and four channels.

Result= 100+20%(200)

Channel 1

(Rule=3)

DC

(Rule=4)

<!-- image -->

Since you gave rule 3 at the store 1, the downstream historical data is not aggregated at this SKU. At the store 2, you give rule as 4, which means the historical data from the downstream SKUs is aggregated to its own historical data. For the WMAPE calculation at the DC, the historical data of the store 1 and store 2 is aggregated to its own historical data.

