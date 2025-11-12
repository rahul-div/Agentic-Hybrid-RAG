## 2.635 Populate PlanArriv:SubstQty

Through this enhancement, the Generate Supply and Demand Links based on Priority process calculates the PlanArriv: SubstQty value based on the Supersession table values and the demands defined as superseded or non-superseded.

If the Generate Supply and Demand Links based on Priority process is run, the PlanArriv: SubstQty field is populated with the quantity (out of the entire PlanArriv quantity) that is permitted to be met by the supply of an alternate item, at the distribution demand levels.

For the entire PlanArriv: SubstQty quantity that is permitted to be met by the supply of an alternate item at the distribution demand level, if there is supply for the primary and alternate items, the plan ship demand will be pegged to the primary item supply first and then the remaining demand quantity will be pegged to the alternate item supply.

To populate PlanArriv: SubstQty, run the Calculate Master Plan process for all independent demands defined as superseded or non-superseded and then run the Generate Supply and Demand Links based on Priority process. When the Generate Supply and Demand Links based on Priority process is run, the IndDmdLink and OrderLink tables are populated for all demands and supplies with the supply type of 18 (refers to Superseded Supply).

