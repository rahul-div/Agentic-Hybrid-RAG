## 0.482 Configure SCPO system properties

SCPO applications use configurable properties to govern behavior or performance in the various application pages or algorithms. Many values are set during installation as defaults, but you can edit the values in the System Properties page.

Changes made in the System Properties page only apply to the application server. In a clustered configuration, the property changes are automatically propagated to all servers in the cluster. Some properties require the servers to be restarted to take effect. Changes required for SRE (algorithm) installations must be made to the corresponding file on the SRE server.

To change properties on the server, see the Supply Chain Planning and Optimization Installation/Administration Guide .

Select SCPO Suite from the Application drop-down list on the System Properties page to view the SCPO properties. Properties are grouped by logical categories.

Note : An X in the Restart Platform Server column indicates that you must restart the Platform Server whenever you change the respective property values.

