## 0.670 Firm Primary Plan Order

When the Firm action or Commit action is performed through Enterprise Supply Planning Workbench for the changes performed, only primary plan orders are firmed (PlanOrder:FirmPlanSw = 1). All the related co-product plan orders are not firmed. However, Co-Product Order type (PlanOrder:CoProdOrderType) is changed to 2.

Note : You should not firm the co-product plan orders manually (for example, setting the PlanOrder:FirmPlanSw = 1 for the co-product plan orders).

Calculate Master Plan creates a co-product supply (co-product plan order) for firm plan orders and scheduled receipts while processing them. The FirmPlanSw for these co-product plan orders is set to 0. They can be identified by Co-Product Order type (PlanOrder:CoProdOrderType).

