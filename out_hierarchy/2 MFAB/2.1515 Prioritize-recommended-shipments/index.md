## 2.1515 Prioritize recommended shipments

Depending on the prioritization mode you select on the Build Transportation Loads process page, there are certain sort criteria that the process uses before it addresses any of the user-specified prioritization criteria.

On a specific transportation lane, the first two attributes that the Build Transportation Load process uses to sort recommended shipments are RecShip:MustGoSw (descending order) and RecShip:DepartureDate (ascending order). When there are recommended shipments on multiple transportation modes, Network:Rank is used as the first criterion before MustGoSw and DepartureDate.

