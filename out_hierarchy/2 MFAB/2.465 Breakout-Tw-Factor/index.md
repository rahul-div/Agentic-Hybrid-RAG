## 2.465 Breakout Tw Factor

The option helps in the LPOpt-MAP cleanup workflow to assign priorities to the demand requests based on a time factor. The actual demand priority in pegging is the sum of a demand layer's priority and time weight factor. Depending on the option value, the time weight factor is calculated as number of days the demand exists from the start of the plan horizon divided by 10000. The demands with promise dates before the plan current date are assigned a time weight factor of 0.

- l If the option value is 0, the time weight factor depends on the actual demand promise date.
- l If the option value is set to 1, the time weight factor depends on the bucketized demand promise date.
- l If the option value is set to 2, the time weight factor depends on the LP plan date.

Default value: 0

