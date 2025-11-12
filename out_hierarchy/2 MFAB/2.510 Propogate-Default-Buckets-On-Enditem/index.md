## 2.510 Propogate Default Buckets On Enditem

By default, if there are no demand or safety stock consumers on the end-SKU (until a much later date), buckets are not propagated on the SKU until the demand or safety stock consume date. If the option is set to True , the buckets are propagated on the end SKUs as well. More buckets are created and the option can cause an increase in memory or runtime. If there is unexplainable build-ahead because of exact network on end-SKUs, you can use the option.

Default:

False

