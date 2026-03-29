import { useEffect, useState } from 'react';
import { getMemories, deleteMemory, updateMemory } from '../lib/api';
import { Trash2, Edit2, ChevronLeft, ChevronRight } from 'lucide-react';

export default function Memories() {
  const [memories, setMemories] = useState<any[]>([]);
  const [total, setTotal] = useState(0);
  const [page, setPage] = useState(0);
  const [filter, setFilter] = useState({ fact_type: '', lifecycle: '' });
  const [editing, setEditing] = useState<string | null>(null);
  const [editContent, setEditContent] = useState('');
  const limit = 20;

  const load = () => {
    getMemories({
      limit, offset: page * limit,
      fact_type: filter.fact_type || undefined,
      lifecycle: filter.lifecycle || undefined,
    }).then((d) => {
      setMemories(d.memories || []);
      setTotal(d.count || 0);
    }).catch(console.error);
  };

  useEffect(load, [page, filter]);

  const handleDelete = async (factId: string) => {
    if (!confirm('Delete this memory?')) return;
    await deleteMemory(factId);
    load();
  };

  const handleUpdate = async (factId: string) => {
    await updateMemory(factId, editContent);
    setEditing(null);
    load();
  };

  return (
    <div>
      <h2 className="text-xl font-semibold text-white mb-4">Memories</h2>

      {/* Filters */}
      <div className="flex gap-3 mb-4">
        <select
          className="bg-slate-800 border border-slate-700 rounded px-3 py-1.5 text-sm text-slate-300"
          value={filter.fact_type}
          onChange={(e) => { setFilter(f => ({ ...f, fact_type: e.target.value })); setPage(0); }}
        >
          <option value="">All types</option>
          <option value="semantic">Semantic</option>
          <option value="episodic">Episodic</option>
          <option value="opinion">Opinion</option>
          <option value="temporal">Temporal</option>
        </select>
        <select
          className="bg-slate-800 border border-slate-700 rounded px-3 py-1.5 text-sm text-slate-300"
          value={filter.lifecycle}
          onChange={(e) => { setFilter(f => ({ ...f, lifecycle: e.target.value })); setPage(0); }}
        >
          <option value="">All states</option>
          <option value="active">Active</option>
          <option value="warm">Warm</option>
          <option value="cold">Cold</option>
          <option value="archived">Archived</option>
        </select>
        <span className="text-sm text-slate-500 self-center ml-auto">
          {total} memories
        </span>
      </div>

      {/* Table */}
      <div className="bg-slate-800 rounded-lg border border-slate-700 divide-y divide-slate-700">
        {memories.map((m: any) => (
          <div key={m.fact_id} className="px-4 py-3">
            {editing === m.fact_id ? (
              <div className="flex gap-2">
                <textarea
                  className="flex-1 bg-slate-900 border border-slate-600 rounded p-2 text-sm text-white"
                  value={editContent}
                  onChange={(e) => setEditContent(e.target.value)}
                  rows={3}
                />
                <div className="flex flex-col gap-1">
                  <button
                    onClick={() => handleUpdate(m.fact_id)}
                    className="px-3 py-1 bg-blue-600 text-white text-xs rounded hover:bg-blue-700"
                  >Save</button>
                  <button
                    onClick={() => setEditing(null)}
                    className="px-3 py-1 bg-slate-700 text-white text-xs rounded hover:bg-slate-600"
                  >Cancel</button>
                </div>
              </div>
            ) : (
              <div className="flex items-start gap-3">
                <div className="flex-1 min-w-0">
                  <p className="text-sm text-white whitespace-pre-wrap break-words">
                    {m.content}
                  </p>
                  <div className="flex gap-3 mt-1">
                    <span className="text-xs text-blue-400">{m.fact_type}</span>
                    <span className="text-xs text-slate-500">{m.fact_id?.slice(0, 8)}</span>
                    <span className="text-xs text-slate-600">{m.created_at?.slice(0, 10)}</span>
                    {m.importance > 0.7 && (
                      <span className="text-xs text-amber-400">imp: {m.importance}</span>
                    )}
                  </div>
                </div>
                <div className="flex gap-1">
                  <button
                    onClick={() => { setEditing(m.fact_id); setEditContent(m.content); }}
                    className="p-1 text-slate-500 hover:text-blue-400"
                  ><Edit2 size={14} /></button>
                  <button
                    onClick={() => handleDelete(m.fact_id)}
                    className="p-1 text-slate-500 hover:text-red-400"
                  ><Trash2 size={14} /></button>
                </div>
              </div>
            )}
          </div>
        ))}
        {memories.length === 0 && (
          <p className="px-4 py-6 text-sm text-slate-500 text-center">No memories found</p>
        )}
      </div>

      {/* Pagination */}
      <div className="flex items-center justify-between mt-4">
        <button
          onClick={() => setPage(p => Math.max(0, p - 1))}
          disabled={page === 0}
          className="flex items-center gap-1 px-3 py-1.5 bg-slate-800 border border-slate-700 rounded text-sm text-slate-300 disabled:opacity-30"
        ><ChevronLeft size={14} /> Prev</button>
        <span className="text-sm text-slate-500">
          Page {page + 1}
        </span>
        <button
          onClick={() => setPage(p => p + 1)}
          disabled={memories.length < limit}
          className="flex items-center gap-1 px-3 py-1.5 bg-slate-800 border border-slate-700 rounded text-sm text-slate-300 disabled:opacity-30"
        >Next <ChevronRight size={14} /></button>
      </div>
    </div>
  );
}
