## 0.697 Supersession in Calculate Masterplan

Whenever there is a shortage of an item at a location, instead of generating a new planned arrival/planned order, Calculate Masterplan attempts to replenish demands by consuming excess inventory from an alternate item when Supersession is modeled, it is effective for the demand need date and the demand is supersedable. In cases where there is no excess from alternate items, Calculate Masterplan generates planned orders and planned arrivals as per regular Calculate Masterplan logic, respecting constraints.

The planned arrivals generated for a supersedable demand are determined supersedable for the entire quantity so that upstream locations know the distribution demands are supersedable versus nonsupersedable.

