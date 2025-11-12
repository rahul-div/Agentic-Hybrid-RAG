## 0.651 If modeled as a Coproduct:

1. Coproduct will be produced whenever the Primary Product is manufactured on the Production Method.
2. Primary Product will be produced whenever the Coproduct is manufactured on the Production Method.

To model Byproduct, you should set the BYPRODUCTSW field to 1 then the OUTPUTITEM will be modeled as a Byproduct instead of a Coproduct. If modeled as a Byproduct:

1. Byproduct will be produced whenever the Primary Product is manufactured on the Production Method.
2. Byproduct cannot be produced on the Primary Product's Production Method.

In case of Coproduct modeling, the pegging for upstream SKUs of the production method will be based on the Item (Primary or Coproduct) that has originally created the Supply Plan.

