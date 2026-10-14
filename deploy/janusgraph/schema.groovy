// Mirrors src/kp/graph/schema.py. Runs at JanusGraph start-up; safe to re-run.
// Production: version this with the Python meta-model and apply through a migration job.
graph = JanusGraphFactory.open('/etc/opt/janusgraph/janusgraph.properties')
mgmt = graph.openManagement()

['Source', 'Asset', 'Field', 'Concept', 'Term'].each { l ->
  if (!mgmt.containsVertexLabel(l)) mgmt.makeVertexLabel(l).make()
}
['HAS_ASSET', 'HAS_FIELD', 'REFERENCES', 'DERIVED_FROM', 'MAPPED_TO', 'HAS_ATTRIBUTE', 'RELATED_TO',
 'DEFINES', 'MENTIONS'].each { l ->
  if (!mgmt.containsEdgeLabel(l)) mgmt.makeEdgeLabel(l).multiplicity(Multiplicity.SIMPLE).make()
}
if (!mgmt.containsPropertyKey('urn')) {
  urn = mgmt.makePropertyKey('urn').dataType(String.class).cardinality(Cardinality.SINGLE).make()
  mgmt.buildIndex('byUrnUnique', Vertex.class).addKey(urn).unique().buildCompositeIndex()
}
if (!mgmt.containsPropertyKey('name')) {
  name = mgmt.makePropertyKey('name').dataType(String.class).make()
  mgmt.buildIndex('byName', Vertex.class).addKey(name).buildCompositeIndex()
}
mgmt.commit()
