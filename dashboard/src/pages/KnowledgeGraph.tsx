import { useEffect, useRef, useState } from 'react';
import * as d3 from 'd3';
import { getGraph } from '../lib/api';

interface GraphNode {
  id: string;
  label: string;
  type: string;
  importance: number;
}

interface GraphEdge {
  source: string;
  target: string;
  type: string;
  weight: number;
}

const TYPE_COLORS: Record<string, string> = {
  semantic: '#3b82f6',
  episodic: '#22c55e',
  opinion: '#f59e0b',
  temporal: '#a855f7',
};

export default function KnowledgeGraph() {
  const svgRef = useRef<SVGSVGElement>(null);
  const [nodeCount, setNodeCount] = useState(100);
  const [graphData, setGraphData] = useState<{ nodes: GraphNode[]; edges: GraphEdge[] } | null>(null);

  useEffect(() => {
    getGraph(nodeCount).then((d) => {
      setGraphData({ nodes: d.nodes || [], edges: d.edges || [] });
    }).catch(console.error);
  }, [nodeCount]);

  useEffect(() => {
    if (!svgRef.current || !graphData) return;

    const svg = d3.select(svgRef.current);
    svg.selectAll('*').remove();

    const width = svgRef.current.clientWidth;
    const height = svgRef.current.clientHeight;

    const g = svg.append('g');

    // Zoom
    const zoom = d3.zoom<SVGSVGElement, unknown>()
      .scaleExtent([0.1, 4])
      .on('zoom', (event) => g.attr('transform', event.transform));
    svg.call(zoom);

    // Simulation
    const simulation = d3.forceSimulation(graphData.nodes as any)
      .force('link', d3.forceLink(graphData.edges as any).id((d: any) => d.id).distance(80))
      .force('charge', d3.forceManyBody().strength(-120))
      .force('center', d3.forceCenter(width / 2, height / 2))
      .force('collision', d3.forceCollide().radius(20));

    // Edges
    const link = g.append('g')
      .selectAll('line')
      .data(graphData.edges)
      .join('line')
      .attr('stroke', '#475569')
      .attr('stroke-opacity', 0.4)
      .attr('stroke-width', (d) => Math.max(1, d.weight * 2));

    // Nodes
    const node = g.append('g')
      .selectAll('circle')
      .data(graphData.nodes)
      .join('circle')
      .attr('r', (d) => 4 + d.importance * 8)
      .attr('fill', (d) => TYPE_COLORS[d.type] || '#64748b')
      .attr('stroke', '#0f172a')
      .attr('stroke-width', 1)
      .call(d3.drag<SVGCircleElement, GraphNode>()
        .on('start', (event, d: any) => {
          if (!event.active) simulation.alphaTarget(0.3).restart();
          d.fx = d.x; d.fy = d.y;
        })
        .on('drag', (event, d: any) => {
          d.fx = event.x; d.fy = event.y;
        })
        .on('end', (event, d: any) => {
          if (!event.active) simulation.alphaTarget(0);
          d.fx = null; d.fy = null;
        }) as any);

    // Tooltips
    node.append('title').text((d) => `${d.label}\nType: ${d.type}\nImportance: ${d.importance}`);

    // Labels for high-importance nodes
    g.append('g')
      .selectAll('text')
      .data(graphData.nodes.filter(n => n.importance >= 0.7))
      .join('text')
      .text((d) => d.label.slice(0, 30))
      .attr('font-size', 9)
      .attr('fill', '#94a3b8')
      .attr('dx', 12)
      .attr('dy', 4);

    simulation.on('tick', () => {
      link
        .attr('x1', (d: any) => d.source.x)
        .attr('y1', (d: any) => d.source.y)
        .attr('x2', (d: any) => d.target.x)
        .attr('y2', (d: any) => d.target.y);
      node
        .attr('cx', (d: any) => d.x)
        .attr('cy', (d: any) => d.y);
      g.selectAll('text')
        .attr('x', (d: any) => d.x)
        .attr('y', (d: any) => d.y);
    });

    return () => { simulation.stop(); };
  }, [graphData]);

  return (
    <div>
      <div className="flex items-center justify-between mb-4">
        <h2 className="text-xl font-semibold text-white">Knowledge Graph</h2>
        <div className="flex items-center gap-3">
          <label className="text-sm text-slate-400">Max nodes:</label>
          <input
            type="number"
            value={nodeCount}
            onChange={(e) => setNodeCount(Number(e.target.value))}
            className="w-20 bg-slate-800 border border-slate-700 rounded px-2 py-1 text-sm text-white"
          />
          {/* Legend */}
          <div className="flex gap-2 ml-4">
            {Object.entries(TYPE_COLORS).map(([type, color]) => (
              <span key={type} className="flex items-center gap-1 text-xs text-slate-400">
                <span className="w-2 h-2 rounded-full" style={{ backgroundColor: color }} />
                {type}
              </span>
            ))}
          </div>
        </div>
      </div>

      <div className="bg-slate-800 rounded-lg border border-slate-700" style={{ height: '600px' }}>
        <svg ref={svgRef} width="100%" height="100%" />
      </div>

      {graphData && (
        <p className="text-xs text-slate-500 mt-2">
          {graphData.nodes.length} nodes, {graphData.edges.length} edges
        </p>
      )}
    </div>
  );
}
