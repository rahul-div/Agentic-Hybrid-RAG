## 0.768 Notes :

- l If item1 can be substituted by item2 and in the same time period item2 is substituted by item1, a loop is formed. The ESP solvers do not support loops in product substitution.
- l For an Item, Loc, and AltItem combination in the Supersession table, AltItem cannot be substituted in a time varying manner with different DrawQty.
- l Product substitution is supported only in the following scenarios:
- o In the Supersession table, the substitution relationship needs to be defined for SKUs with independent demands (finished good SKU). If there is insufficient supply at the these SKUs, MAP and LP solvers search upstream in the supply path of these SKUs to meet these demands. If the substitution relationship needs to be defined for subordinate SKUs (not finished SKUs), this substitution relation needs to be defined in the AltBOM table (instead of the Supersession table).
- o In the Supersession table, a location is not defined for the substitution relationship.

Product substitution is not supported, if the location defined for a substitution relationship is the source location and not the location where the independent demands are placed.

- l MAP : Does not support the effective and discontinue dates for product substitution.
- l LPOpt : Does not support product substitution if the discontinue date is earlier than the effective date, provided both dates are within the planning horizon. The use of substitutes is minimized based on the objectives selected in the Define Optimization Goals process page.

