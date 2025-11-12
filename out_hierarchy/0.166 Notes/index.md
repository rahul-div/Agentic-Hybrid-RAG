## 0.166 Notes :

- l If the Default search check box is selected, a Search drop-down list is displayed.
- l You can edit both static filters and dynamic filters.
- l All the dynamic filters applied on the page, are displayed on the &lt;Tablename&gt;: Filtered columns pane. You can remove one more dynamic filters at a time, without refreshing the page.

The system applies dynamic column filters to all pages in a paged user view. That is, if you apply dynamic column filter on a page, that filter is applied to all pages when you navigate between pages.

1. To apply dynamic filtering:
- a. On a Flexible Editor page, click Filter . The Add Filter dialog box is displayed.
- b. Select the Column , Operator , and Value on which you want to filter.

Note : You can select multiple values by using CTRL+Click. Multi-selection of values depends on the operator that you have selected. For example, for the "=" operator you can select multiple values.

- c. Click Add . The Flexible Editor displays only those values that meet the filter criteria (see Example of filter by column). Many Flexible Editor operations, such as adding a row, with the help of Related Pages navigation, or re-executing a search, cause the data to be requeried. When this occurs, filtering is lost until you reapply the filter. You cannot filter paged or grouped columns.

CAUTION : Application of filters for Flexible Editor page has cumulative effects. Before the application of a new filter for a new FE page, you must return to the original data by refreshing your original search.

You can also add, edit and delete column filters on the Column Filter tab of the &gt; Column Properties window.

2. To apply a column filter:
- a. On the Column Properties window, click the Column Filters tab.
- b. Click Add . The Add Filter dialog box is displayed.
3. To edit a column filter, select the check box next to the FE column filter to edit and click Edit . The Edit Filter dialog box is displayed.
4. To delete a column filter, select the check box next to the FE column filter to delete and click Delete .

