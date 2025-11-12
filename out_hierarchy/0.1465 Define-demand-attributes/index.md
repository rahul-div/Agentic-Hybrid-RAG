## 0.1465 Define demand attributes

In specific scenarios, the business requirement might be such that the priorities of alternates depend on the independent demand that is planned. For example, for a set of demands, sourcing from China is of higher priority than sourcing from Japan and the priorities are reversed for another set of demands. Some requirements may be such that it requires specific alternates to be disabled.

You can use the demand attribute based alternate selection function of the MAP solver to set priorities for the alternates dynamically and to disable alternates, based on the demand planned.

1. When you define the initial data, specify the attribute associated with a production, purchase, or sourcing method using the following fields:
2. l ProductionMethod:Attrib
3. l PurchaseMethod:Attrib
4. l Sourcing:Attrib
2. Use the CustOrderAttrib or DmdGroupAttrib tables to define the attributes for a customer or forecast order.

Based on the attribute set for a supply method and the attribute value defined in CustOrderAttrib, for an order you can define a supply method as primary and another supply method as alternate and for another order you can reverse the choice of primary and alternate or set only one supply path.

For demand based alternate selection, the CustOrderAttrib:AttribType must be 1. You can set the CustOrderAttrib:NumAttribVal accordingly.

