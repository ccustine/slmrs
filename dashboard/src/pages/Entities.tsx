import { useEffect, useState } from 'react';
import { getEntities } from '../lib/api';
import { Users } from 'lucide-react';

const TYPE_COLORS: Record<string, string> = {
  person: 'text-blue-400 bg-blue-400/10',
  org: 'text-purple-400 bg-purple-400/10',
  place: 'text-green-400 bg-green-400/10',
  concept: 'text-amber-400 bg-amber-400/10',
};

export default function Entities() {
  const [entities, setEntities] = useState<any[]>([]);
  const [loading, setLoading] = useState(true);
  const [sortField, setSortField] = useState<'fact_count' | 'name'>('fact_count');
  const [sortAsc, setSortAsc] = useState(false);
  const [typeFilter, setTypeFilter] = useState('');

  useEffect(() => {
    setLoading(true);
    getEntities()
      .then((d) => setEntities(d.entities || d || []))
      .catch(console.error)
      .finally(() => setLoading(false));
  }, []);

  const filtered = entities
    .filter((e) => !typeFilter || e.entity_type === typeFilter)
    .sort((a, b) => {
      const mul = sortAsc ? 1 : -1;
      if (sortField === 'fact_count') return (a.fact_count - b.fact_count) * mul;
      return (a.canonical_name || '').localeCompare(b.canonical_name || '') * mul;
    });

  const toggleSort = (field: 'fact_count' | 'name') => {
    if (sortField === field) setSortAsc(!sortAsc);
    else { setSortField(field); setSortAsc(field === 'name'); }
  };

  if (loading) {
    return (
      <div>
        <h2 className="text-xl font-semibold text-white mb-4">Entities</h2>
        <p className="text-sm text-slate-400">Loading...</p>
      </div>
    );
  }

  return (
    <div>
      <div className="flex items-center justify-between mb-4">
        <div className="flex items-center gap-2">
          <Users size={20} className="text-slate-400" />
          <h2 className="text-xl font-semibold text-white">Entities</h2>
          <span className="text-sm text-slate-500 ml-2">{filtered.length} total</span>
        </div>
        <select
          className="bg-slate-800 border border-slate-700 rounded px-3 py-1.5 text-sm text-slate-300"
          value={typeFilter}
          onChange={(e) => setTypeFilter(e.target.value)}
        >
          <option value="">All types</option>
          <option value="person">Person</option>
          <option value="org">Organization</option>
          <option value="place">Place</option>
          <option value="concept">Concept</option>
        </select>
      </div>

      <div className="bg-slate-800 rounded-lg border border-slate-700">
        {/* Header */}
        <div className="grid grid-cols-[1fr_120px_100px] px-4 py-2 border-b border-slate-700 text-xs text-slate-500 uppercase tracking-wider">
          <button onClick={() => toggleSort('name')} className="text-left hover:text-slate-300">
            Name {sortField === 'name' && (sortAsc ? '↑' : '↓')}
          </button>
          <span>Type</span>
          <button onClick={() => toggleSort('fact_count')} className="text-right hover:text-slate-300">
            Facts {sortField === 'fact_count' && (sortAsc ? '↑' : '↓')}
          </button>
        </div>

        {/* Rows */}
        <div className="divide-y divide-slate-700">
          {filtered.length === 0 ? (
            <p className="px-4 py-6 text-sm text-slate-500 text-center">No entities found</p>
          ) : (
            filtered.map((e: any, i: number) => (
              <div key={e.entity_id || i} className="grid grid-cols-[1fr_120px_100px] px-4 py-2.5 items-center">
                <span className="text-sm text-white truncate">{e.canonical_name}</span>
                <span className={`px-2 py-0.5 rounded text-xs w-fit ${TYPE_COLORS[e.entity_type] || 'text-slate-400 bg-slate-700'}`}>
                  {e.entity_type}
                </span>
                <span className="text-sm text-slate-300 text-right">{e.fact_count}</span>
              </div>
            ))
          )}
        </div>
      </div>
    </div>
  );
}
