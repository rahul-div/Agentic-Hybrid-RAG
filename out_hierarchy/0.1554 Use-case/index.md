## 0.1554 Use case

Safety Stock planning with expired lots

When Safety Stock is modeled on a SKU with Expiry, dip in SS profile needs to be considered when excess lots expires, ProjOH and ProjEOH should be adjusted dynamically by SPARQ solver.

Consider a customer order demand of quantity 20 on 9th March 2022, and SS requirement of quantity 300 on 13th March 2022 with Raw Material (RM) inventory available of quantity 450 with ExpDate as 16th March 2022. The MinShelfLifeDur modeled for RM in the SKUPerishableParam table is two days.

