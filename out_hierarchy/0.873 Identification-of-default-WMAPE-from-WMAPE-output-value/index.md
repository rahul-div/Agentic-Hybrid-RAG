## 0.873 Identification of default WMAPE from WMAPE output value

The Calculate WMAPE process uses default types and computations for MAPE calculation. It chooses either a default or the computed value as the final MAPE, based on data conditions. This enhancement allows you to understand whether the process uses the default or computed values. You can also view what type of default and computed values are used to arrive at the final MAPE value.

WMAPEMetrics:MapeCalcOpt column displays the default options of the calculated MAPE value.

Following table lists various conditions and their display names on the Flexible Editor. Domain Value is the value read into the column MapeCalcOpt.

| Display Name    |   Domain Name | Conditions                                                           |
|-----------------|---------------|----------------------------------------------------------------------|
| DefaultWmape    |             0 | Default WMAPE when WMAPE is neither computed nor sourced externally. |
| DefaultWmape1   |             1 | Default WMAPE for possible end of life items.                        |
| DefaultWmape2   |             2 | Default WMAPE for possible new product introduction.                 |
| DefaultWmape3   |             3 | Default WMAPE when sales exist but forecast is non- existent.        |
| DefaultWmape4   |             4 | Default WMAPE when forecast exists but sales is non- existent.       |
| DefaultWmape5   |             5 | Default WMAPE for non-existent sales and forecast data.              |
| DefaultWmape6   |             6 | Default WMAPE for insufficient number of sales observations.         |
| DefaultWmape7   |             7 | Cap on final WMAPE calculated without any bias adjustment.           |
| DefaultWmape8   |             8 | Cap on final WMAPE calculated with bias adjustment.                  |
| DmdLumpiness    |             9 | HigherlevelWmape < DmdLumpiness < Wmape                              |
| DmdLumpinessAdj |            10 | HigherLevelWmapeAdj < DmdmLumpinessAdj < WmapeAdj                    |
| Wmape           |            11 | HigherLevelWmape < Wmape < DmdLumpiness                              |

| Display Name                                           |   Domain Name | Conditions                                                                                                                                                                                                                         |
|--------------------------------------------------------|---------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| WmapeAdj                                               |            12 | HigherLevelWmapeAdj < WmapeAdj < DmdmLumpinessAdj                                                                                                                                                                                  |
| HigherLevelWmape                                       |            13 | DmdLumpiness < HigherLevelWmape < Wmape                                                                                                                                                                                            |
| HigherLevelWmapeAdj                                    |            14 | DmdLumpinessAdj < HigherLevelWmapeAdj < WmapeAdj                                                                                                                                                                                   |
| Wmape, HigherLevelWmape is greater than Wmape          |            15 | Wmape < HigherLevelWmape                                                                                                                                                                                                           |
| WmapeAdj, HigherLevelWmapeAdj is greater than WmapeAdj |            16 | WmapeAdj < HigherLevelWmapeAdj                                                                                                                                                                                                     |
| Wmape, Higher Calendar does not exist                  |            17 | Wmape Higher Calendar does not exist.                                                                                                                                                                                              |
| WmapeAdj, Higher Calendar does not exist               |            18 | WmapeAdj Higher Calendar does not exist.                                                                                                                                                                                           |
| Negative Mape, Setting to DefaultWmape                 |            19 | Negative Mape, setting to DefaultWmape.                                                                                                                                                                                            |
| Need to be Computed                                    |            99 | The MapeCalcOpt values for SKUs were not set due to one of the following reasons: l Process error l User cancellation l If patch has been applied recently and the WMAPE process has not been rerun to set the MapeCalcOpt values. |

