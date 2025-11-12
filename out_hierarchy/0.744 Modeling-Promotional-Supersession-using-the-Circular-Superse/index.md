## 0.744 Modeling Promotional Supersession using the Circular Supersession

When phasing in a product temporarily for promotional purposes, the Supersession algorithm plans related items simultaneously. For example, when replacing plain chocolate (Chocolate A) with a Halloween chocolate (Chocolate B) during Halloween season and then replacing Chocolate B with Chocolate A when the season ends (and when demand for chocolate can be met by either plain or Halloween chocolate), the related items (Chocolate A and Chocolate B) are planned together.

You may run periodic promotions of the base product. Often these promotional products have product or item numbers that are different from the original base product. You may run certain promotions, such as coupon, movie, game, or some other types of promotions where you can consume all or a part of the existing older inventory before the start of a promotion.

In this case, after the promotion is completed promotional inventory should be consumed before returning to the base version. You can set dates for the promotion, production, and so on and manage the dates for forecasting the promotion through the DFU-to-SKU maps, and the transition dates through the Supersession table.

Depending on the business case you can model promotional Supersession in many ways in DeepTree. In the example, BASE is the base version and PROMO is the promotional version.

In some cases, you may want to launch the promotional product based on the depletion of inventory of the base product. However, because of marketing considerations, the cut over from the base to the promotional product cannot be delayed beyond a certain date (referred to here as a partially hard cut over). In this case, the cut over from the base to the promotional product occurs either based on the complete depletion of inventory of the base product or on a certain user-defined date, whichever happens earlier. Also, the return to the base product is based on the complete depletion of the inventory of the promotional product.

