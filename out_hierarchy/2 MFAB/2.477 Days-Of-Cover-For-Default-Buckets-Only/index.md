## 2.477 Days Of Cover For Default Buckets Only

The option is valid only when the Exact Network option is used and the Net Days Cover option is False.

If the option value is True, the behavior for the minimum or maximum days of cover constraints is as follows:

- l For all SKUs that have minimum or maximum days of cover requirements buckets corresponding to the default buckets are created.
- l TheSKUs will have days of cover constraints pertaining only to default buckets created.
- l The prorate factor for days of cover will be calculated based on the default buckets, instead of the exact buckets.

The option ensures that the days of cover requirements are met on the default buckets and only on the default buckets.

Default:

False

