## 0.741 Supersession algorithms

Obsolete Supersession and Circular Supersession are the types of Supersession in DeepTree.

- l Obsolete Supersession models the transition of an old item to a new item. Circular Supersession models the transition from item A to item B and back to item A, or no new supply is created for alternate item to satisfy the demand of primary item.
- l Circular Supersession is used when there are circular rows in the Supersession table at the SKU level and if there are rows for A to B and B to A for a location or a set of locations or all the locations (irrespective of the Eff and Disc) in the Supersession table.
- l In Obsolete Supersession, the existing supply of the alternate item is consumed to satisfy the demand of the primary item before using the existing supply of the primary items and then fresh supply. Circular supersession consumes existing supply of the primary item and then existing supply of the alternate item supply and then creates fresh supply of the primary item.

