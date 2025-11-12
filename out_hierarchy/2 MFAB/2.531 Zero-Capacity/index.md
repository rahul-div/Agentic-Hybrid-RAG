## 2.531 Zero Capacity

The option value specifies a threshold such that if a resource capacity is equal to or below the threshold, the capacity is considered as zero capacity. The option value is used along with the production rate to determine if a resource capacity can be considered as zero. For example, if Zero Capacity is 0.01, a capacity of 1 is considered zero if the production rate is 0.001 because capacity multiplied by production rate (1 * 0.001) is 0.001, which is less than the Zero Capacity value.

Default: 0.01

Camp Warmstart Softfix Override

Enables you to override to the soft fixing of the operation plans when there is a conflict between soft fixing and campaign minimum quantity. Disable this option if the campaign minimum quantity should

override the soft fixing of operation plans. By default, this option is enabled.

Default: 1

Extend MRT Post Campaign

Enables you run the campaign operation beyond the campaign duration to respect the minimum run time when the campaign operation starts at the end of campaign duration. If you disable this option, the

campaign operation will not extend beyond the campaign duration even if it violates the campaign minimum run time.

Default: 1

