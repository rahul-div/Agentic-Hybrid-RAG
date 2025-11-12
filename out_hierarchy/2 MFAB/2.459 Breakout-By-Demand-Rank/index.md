## 2.459 Breakout By Demand Rank

- l If the option value is False , breakout is performed based on the demand layer priorities.
- l If the option value is set to True , breakout is performed based on the raw demand requests, that is, the individual demand priorities.

The option is used in conjunction with the Time weighted breakout option. The integer part of the breakout rank is the demand priority and the decimal part of the rank is calculated based on the Breakout Tw Factor option value.

The breakout based on individual demand priorities cannot be read correctly by MAP. Therefore, the LPOpt-MAP cleanup workflow does not support the Breakout By Demand Rank option. LPOpt lotsizing heuristic does not support the option.

Default value: False

