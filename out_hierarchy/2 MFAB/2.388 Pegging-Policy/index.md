## 2.388 Pegging Policy

Select one of the following values:

- l First In First Out : This policy ensures that the existing supply and supply that arrives first is consumed first. The supplies are considered in the ascending order of the supply dates. The first supply is pegged to the first unpegged demand order (the demands are ordered by ascending scheduled dates).
- l Assign To Stock : In this policy, the supplies are considered in the ascending order of the supply dates. From each supply, the first allocation is for maintaining the stock level, after ensuring that the demands thereafter are not impacted. The remaining supply is then pegged to the first unpegged demand order (the demands are ordered by ascending need dates).

The supply and demand links are generated based on the policy selected in this field.

