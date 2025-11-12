## 0.1056 Notes :

- l If you specify time-phased build ahead limits, only one build ahead limit is considered for the entire plan horizon.
- l Within the plan horizon, the minimum of the MaxCovDur values is used as the build ahead limit.
- l If none of the MaxCovDur values fall within the plan horizon, the minimum of the MaxCovDur values in the time period 1 January 1970 to plan start date is used as the build ahead limit.
2. For the Generate Master Plan (MAP) process to consider the local build ahead limit, use the field of the SRE\_NODE\_CONFIG\_PROPS table in the WWF schema.

