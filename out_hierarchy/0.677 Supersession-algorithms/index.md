## 0.677 Supersession algorithms

Two primary Supersession options are Obsolete Supersession and Circular Supersession.

Obsolete Supersession models the transition of an old item to a new item. Circular Supersession can model the transition from item A to item B and back to item A, or it can be used to model substitution use cases.

Obsolete Supersession is used when the rows in the Supersession table do not include circularity at an item level. Use Obsolete Supersession when there is no Supersession from Item A to Item B and back to Item A, and none in the form of A to B, B to C, C to D, D to A.

Circular Supersession is used when there are circular rows in the Supersession table at the item level. If there are rows for A to B and B to A in the Supersession table then the Circular Supersession algorithm is used, even if the reverse relationships occur at different locations that have not impact on one another.

There are several difference in the way these two algorithms work. One of the key differences is that Obsolete Supersession logic has a preference for using existing supply of the old item to consume new item demands, before using available new item supply. Circular Supersession has a preference for using any existing primary item supply first, before using available alternate item supply.

IMPORTANT : The support for circular supersession by the Calculate Master Plan process is disabled.

