## 2.3 Attribute matching :

Demands 1 and 2 have attribute requirements as defined in the Table-1 of the above figure. It should be noted that there are String and Numeric attributes defined while the product also supports Date attributes in the same way as Numeric attributes.

Attribute ANY is defined when the demand has no preference on the attribute value as defined in Demand 2 for AFAB and ASSY.

Tables 2 to 7 represent the WIP Lots available at every stage with the attributes at each stage. Note that every downstream stage includes the attributes of the upstream selections. This will be available in the customer transaction systems and extracted from there.

The algorithm selects the WIP lots by considering the attributes and values at each stage to satisfy the demand. For example, entire Demand 1 could be met by the WIP lots available after the TEST stage, but algorithm will choose only 120 units of inventory and goes upstream to find WIP lots for the remaining 380 and so on.

