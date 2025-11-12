## 2.551 Fix Tolerance

The option value is used to calculate the tolerance to identify which variables must be fixed. To calculate the tolerance, the option value is used as the negative exponent of 10. If it is set to a positive number for example, 5, the tolerance is 10^-5. If the option value is set to a negative number, an alternate scheme using the max dual residual is used for variable fixing.

Default: 5

