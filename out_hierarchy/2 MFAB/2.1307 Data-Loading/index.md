## 2.1307 Data Loading

Whenever a search is run, the results are loaded for the entire search, up to the maximum number of records selected in the Slider Control. Depending upon the view, further data loading is decided.

- l List View: When the List View is displayed, the data for all selected table columns is loaded onto the page. Whenever the selected columns are modified based on the properties, the search results is reloaded from the database. When the sorting of columns is complete, the search results is refreshed in the memory according to the new sorting chosen.
- l Thumbnail Graph View: When the Thumbnail View is displayed, the SKU projection data for the list of Search Results SKUs is loaded onto the page. Loading of the data is done in batches. The data loaded in the batches is appended to the Graph view. As the data loading process occurs in the background, the data loading process is completed without interruption unless you click Cancel Load . If the calendar or graph options are changed in The Details View, the projection data is retrieved again from the database on clicking Reload on the Thumbnail Graph View.
- l Detail View: When the Detail View is displayed, Projection details for the first SKU in the Search, or the selected SKU from either the List View or Thumbnail View is loaded onto the page. You can navigate to next or previous SKUs by clicking Previous / Next.

