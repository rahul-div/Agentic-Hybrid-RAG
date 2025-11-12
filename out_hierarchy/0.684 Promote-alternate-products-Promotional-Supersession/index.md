## 0.684 Promote alternate products: Promotional Supersession

When phasing in a product temporarily for promotional purposes, the Supersession algorithm plans related items simultaneously. For example, when replacing plain chocolate (Chocolate A) with Halloween chocolate (Chocolate B) during Halloween season and then replacing Chocolate B with Chocolate A when the season ends (and when demand for chocolate can be met by either plain or Halloween chocolate), the related items (Chocolate A and Chocolate B) are planned together.

You may run periodic promotions of a base product. Often these promotional products have product or item numbers that differ from the original base product. You may run certain promotions, such as coupon, movie, game or some other type of promotion where you want to consume all or part of the existing older inventory before beginning the promotion.

What makes this case different from ones where the product is replaced, is that once the promotion has completed, you want to fully consume the promotional inventory before returning to the base version. You may want to set certain dates when the promotion must occur, when the production must occur, and so forth. In such a case, you manage the dates for forecasting the promotion via the DFU-to-SKU maps, and the transition dates via the Supersession table.

Depending on the business case, there are several ways in which you can model promotional Supersession in Masterplanning or ESP. The following examples illustrate common use cases for promotional Supersession. In the example, BASE is the base version, and PROMO is the promotional version.

