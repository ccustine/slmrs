import { useEffect, useState } from 'react';
import { getLifecycleStatus, compactLifecycle } from '../lib/api';
import { Archive, Play } from 'lucide-react';

const STATE_COLORS: Record<string, { bar: string; text: string }> = {
  active: { bar: 'bg-green-500', text: 'text-green-400' },
  warm: { bar: 'bg-amber-500', text: 'text-amber-400' },
  cold: { bar: 'bg-blue-500', text: 'text-blue-400' },
  archived: { bar: 'bg-slate-500', text: 'text-slate-400' },
};

export default function Lifecycle() {
  const [status, setStatus] = useState<any>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [compactResult, setCompactResult] = useState<any>(null);
  const [compacting, setCompacting] = useState(false);

  const load = () => {
    setLoading(true);
    getLifecycleStatus()
      .then(setStatus)
      .catch((e) => setError(e.message))
      .finally(() => setLoading(false));
  };

  useEffect(load, []);

  const handleCompact = async (dryRun: boolean) => {
    setCompacting(true);
    setCompactResult(null);
    try {
      const result = await compactLifecycle(dryRun);
      setCompactResult({ ...result, dryRun });
      if (!dryRun) load();
    } catch (e: any) {
      setError(e.message || 'Compact failed');
    }
    setCompacting(false);
  };

  if (loading) {
    return (
      <div>
        <h2 className="text-xl font-semibold text-white mb-4">Lifecycle</h2>
        <p className="text-sm text-slate-400">Loading...</p>
      </div>
    );
  }

  const states = ['active', 'warm', 'cold', 'archived'];
  const counts: Record<string, number> = {};
  let total = 0;
  for (const s of states) {
    counts[s] = status?.[s] ?? status?.counts?.[s] ?? 0;
    total += counts[s];
  }

  return (
    <div>
      <div className="flex items-center gap-2 mb-4">
        <Archive size={20} className="text-slate-400" />
        <h2 className="text-xl font-semibold text-white">Lifecycle</h2>
      </div>

      {error && (
        <div className="bg-red-500/10 border border-red-500/30 rounded-lg p-3 mb-4">
          <p className="text-sm text-red-400">{error}</p>
        </div>
      )}

      {/* State distribution bar */}
      <div className="bg-slate-800 rounded-lg border border-slate-700 p-4 mb-4">
        <h3 className="text-sm font-medium text-white mb-3">State Distribution</h3>
        <div className="flex h-6 rounded-full overflow-hidden bg-slate-700 mb-3">
          {total > 0 && states.map((s) => {
            const pct = (counts[s] / total) * 100;
            if (pct === 0) return null;
            return (
              <div
                key={s}
                className={`${STATE_COLORS[s].bar} transition-all`}
                style={{ width: `${pct}%` }}
                title={`${s}: ${counts[s]} (${pct.toFixed(1)}%)`}
              />
            );
          })}
        </div>
        {/* Legend */}
        <div className="flex gap-4">
          {states.map((s) => (
            <div key={s} className="flex items-center gap-1.5">
              <div className={`w-3 h-3 rounded ${STATE_COLORS[s].bar}`} />
              <span className="text-xs text-slate-400 capitalize">{s}</span>
            </div>
          ))}
        </div>
      </div>

      {/* Count cards */}
      <div className="grid grid-cols-2 md:grid-cols-4 gap-3 mb-6">
        {states.map((s) => (
          <div key={s} className="bg-slate-800 rounded-lg border border-slate-700 p-3">
            <p className="text-xs text-slate-500 capitalize">{s}</p>
            <p className={`text-xl font-bold mt-1 ${STATE_COLORS[s].text}`}>{counts[s]}</p>
            {total > 0 && (
              <p className="text-xs text-slate-600 mt-1">
                {((counts[s] / total) * 100).toFixed(1)}%
              </p>
            )}
          </div>
        ))}
      </div>

      {/* Compact controls */}
      <div className="bg-slate-800 rounded-lg border border-slate-700 p-4">
        <h3 className="text-sm font-medium text-white mb-3">Compact Memories</h3>
        <p className="text-xs text-slate-400 mb-3">
          Transition stale memories through lifecycle states based on access patterns.
        </p>
        <div className="flex gap-2">
          <button
            onClick={() => handleCompact(true)}
            disabled={compacting}
            className="flex items-center gap-1 px-3 py-1.5 bg-slate-700 text-slate-300 text-sm rounded hover:bg-slate-600 disabled:opacity-50"
          >
            <Play size={14} /> Dry Run
          </button>
          <button
            onClick={() => handleCompact(false)}
            disabled={compacting}
            className="flex items-center gap-1 px-3 py-1.5 bg-blue-600 text-white text-sm rounded hover:bg-blue-700 disabled:opacity-50"
          >
            <Play size={14} /> Run Compact
          </button>
        </div>

        {compactResult && (
          <div className="mt-3 p-3 bg-slate-900 rounded border border-slate-600">
            <p className="text-xs text-slate-400 mb-1">
              {compactResult.dryRun ? 'Dry run result:' : 'Compact completed:'}
            </p>
            <pre className="text-xs text-slate-300 whitespace-pre-wrap">
              {JSON.stringify(compactResult, null, 2)}
            </pre>
          </div>
        )}
      </div>
    </div>
  );
}
