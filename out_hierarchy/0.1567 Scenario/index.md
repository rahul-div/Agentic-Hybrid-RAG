## 0.1567 Scenario

The dependent demands at the co-pack location (CPK) can be unconstrained, so that the co-packer capacity is fully utilized, and the dependent demand shortages can be indicated to the manufacturing plants.

- l Plant-1 and Plant-2 are chocolate manufacturing plants
- l FG1, FG2, FG3, FG4 are different brand/size of chocolates For example, FG1 = Milk chocolate, FG2 = Nut chocolate etc.
- l The chocolates are shipped to DC after they are manufactured
- l These wrapped chocolates are sent to co-packers
- l Co-packing is a simple process of putting them into plastic bags. The plastic bags contain different ratios of chocolates and are sold in super markets.
- l Co-packing is done by contractors. The same contractors may also do co-packing for other chocolate manufacturer. All they do is, keep chocolates in bags and send the bags to DC. For example, co-packing of four different FGs into a bag.
- l The co-packer commits the co-packing capacity to the chocolate manufacturer who wants to utilize the provided capacity
- l Co-packed item is sent back to DC

Note : Sometimes, planning may not be able to provide all the ingredients at the same time to copacker. Hence, they need soft-constraining of BOM at this co-pack location, which is on FG1/FG2/FG3/FG4 @CPK. The BOM subordinates can be met late when the Unconstrained Dependent Demand feature is enabled, and the parent production will not be affected by the availability of the BOM.

Plant 1

Make FG1

FG1 @ PL1

FGl

FG2

<!-- image -->

Plant 2

FGB

FG4

Illustration of the business scenario for Unconstrained Dependent Demand

