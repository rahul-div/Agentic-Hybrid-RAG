## 0.832 Plan scheduled and firm supply

A scheduled supply (scheduled receipt, vehicle load line) has its scheduled or available date and corresponding expiration date. An expiration date for a scheduled supply must be given. Scheduled supply, whose available date is later than its expiration date, is not planned.

A scheduled supply can have the action allowed switch enabled, which means the scheduled supply is identified at a revised date (populated by Calculate Master Plan process) instead of a scheduled date or scheduled arrival date. The revised expiration date is populated in the RevisedExpDate column of the scheduled supply. If the action allowed switch is disabled, then RevisedExpDate for the scheduled supply is the default.

This RevisedExpDate column is populated as:

RevisedExpDate = RevisedDate + Difference between (scheduled supply exp date and scheduled date).

The resource loads are generated for the scheduled supply in the ResLoadDetail table. The expiration date for different resource loads of a single scheduled supply have the same expiration date as the scheduled supply. If action allowed sw = 1, resource loads are populated with a revised expiration date of a scheduled supply.

This logic applies for firm supply (firm plan order and firm plan arrival).

While planning the demands, the scheduled supply expiration date or revised expiration date (if action allowed sw = 1) is compared with the demand requirement expiration date. If it is later than the demand requirement expiration date, the supply is validated for this demand; otherwise, it plans a new supply.

