## 0.66 Add Directory entries

The default page definitions are shipped with the applications. However, you or your system administrator can create customized copies of these default pages. If you have the required permissions, you can make copies of certain page types, add them to your Directory, and then customize them to suit your specific needs. For example, you can create a page that displays data filtered to show information that applies only to a specific location or product. These custom copies are called custom instances and are added to the list of pages available in the Directory after you create them. This ability to create multiple custom instances of the same page allows you to have multiple versions of the same page. You can restrict these individual instances or they can have different properties settings. If you have the necessary permissions, you can share a custom page by publishing the page to one or more users.

Note : You must have at least Directory Manager permission to create new Directory pages. You must have Directory Publishing permission to share your new page with other users.

1. Select Solution Navigation &gt; Directory Manager or search for Directory Manager in the Search field on the application header. The Directory Manager page is displayed.
2. Click Add . The Add Directory Entry page is displayed.
3. Enter a Name and Description for the new page. Directory names cannot contain the double quotation mark (") or tilde (~) characters.

Note : The value in Description is displayed as tooltip when you open the page type and hover on the page title. The hover option works only for following pages:

- l Demand Pegging
- l Demand Workbench
- l Worksheet
- l Exception graphs
- l Flexible Allocation
- l Override Manager
4. Select the page type from the Type drop-down list.

Note : Situation Room page is not created from the Directory Manager.

The list of page types from which you can select depends on the applications that you have installed. The list is arranged by application. Certain common page types, such as Flexible Editor, are displayed in the list under many application names. Selection of an instance that supports Quick Search and Anchor Search displays a new frame with Searches and Additional Properties tabs.

Select the page type under the appropriate application because this determines where the new page will be located in the Directory structure.

Some page types require you to specify additional options that are specific to the application. These options are displayed after you select the page type that requires them. For information on how to specify those type-specific options, see that application's OnLine Expert .

5. In the External Help URL field, include any external URL. You can navigate to this URL using the icon displayed on the page selected in the Type drop-down list.

Note : External Help URL is an optional field.

6. To assign access to the new directory entry, select one of the following options from the Access drop-down list:
2. l Private to &lt;your user name&gt;: Allow access only to yourself.
3. l Publish to all : Allow access to all users.
4. l Publish to : Allow access to specific users. For information on how to assign access to specific users and groups, see Assign access.

Note : Publish to is not supported for Canvas, Canvas Template and Situation Room page types.

As the owner of the directory entry, you automatically have access to the entry. If you do not want access, remove yourself from the access list.

7. If you are creating a Flexible Editor instance, select the table from the Primary Table drop-down list. For other pages, this field might be automatically filled.
8. For many pages, two additional options are displayed:
3. l Quick Search : Select a quick search to display the name of the search. Only prompted searches can be displayed.
4. l Anchor Searches : Select anchor searches to display the specified searches in the Search list. This allows you to easily access commonly used searches.
9. Specify the required properties on the Additional Properties tab.
10. Click Done .

