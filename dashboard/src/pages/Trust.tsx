import { useEffect, useState } from 'react';
import { getTrustScores } from '../lib/api';
import { Shield } from 'lucide-react';

function TrustBar({ score }: { score: number }) {
  const pct = Math.round(score * 100);
  const color = score >= 0.7 ? 'bg-green-500' : score >= 0.3 ? 'bg-amber-500' : 'bg-red-500';

  return (
    <div className="flex items-center gap-2 w-full">
      <div className="flex-1 h-2 bg-slate-700 rounded-full overflow-hidden">
        <div className={`h-full rounded-full ${color}`} style={{ width: `${pct}%` }} />
      </div>
      <span className={`text-xs font-mono w-10 text-right ${
        score >= 0.7 ? 'text-green-400' : score >= 0.3 ? 'text-amber-400' : 'text-red-400'
      }`}>
        {pct}%
      </span>
    </div>
  );
}

export default function Trust() {
  const [scores, setScores] = useState<any[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  useEffect(() => {
    setLoading(true);
    getTrustScores()
      .then((d) => {
        const items = d.scores || d || [];
        items.sort((a: any, b: any) => (b.score || 0) - (a.score || 0));
        setScores(items);
      })
      .catch((e) => setError(e.message))
      .finally(() => setLoading(false));
  }, []);

  if (loading) {
    return (
      <div>
        <h2 className="text-xl font-semibold text-white mb-4">Trust</h2>
        <p className="text-sm text-slate-400">Loading...</p>
      </div>
    );
  }

  const avgScore = scores.length > 0
    ? scores.reduce((sum: number, s: any) => sum + (s.score || 0), 0) / scores.length
    : 0;

  return (
    <div>
      <div className="flex items-center gap-2 mb-4">
        <Shield size={20} className="text-slate-400" />
        <h2 className="text-xl font-semibold text-white">Trust Scores</h2>
      </div>

      {error && (
        <div className="bg-red-500/10 border border-red-500/30 rounded-lg p-3 mb-4">
          <p className="text-sm text-red-400">{error}</p>
        </div>
      )}

      {/* Summary */}
      <div className="grid grid-cols-3 gap-3 mb-6">
        <div className="bg-slate-800 rounded-lg border border-slate-700 p-3">
          <p className="text-xs text-slate-500">Tracked Entities</p>
          <p className="text-lg font-bold text-white mt-1">{scores.length}</p>
        </div>
        <div className="bg-slate-800 rounded-lg border border-slate-700 p-3">
          <p className="text-xs text-slate-500">Average Score</p>
          <p className={`text-lg font-bold mt-1 ${
            avgScore >= 0.7 ? 'text-green-400' : avgScore >= 0.3 ? 'text-amber-400' : 'text-red-400'
          }`}>
            {(avgScore * 100).toFixed(0)}%
          </p>
        </div>
        <div className="bg-slate-800 rounded-lg border border-slate-700 p-3">
          <p className="text-xs text-slate-500">High Trust (70%+)</p>
          <p className="text-lg font-bold text-green-400 mt-1">
            {scores.filter((s: any) => (s.score || 0) >= 0.7).length}
          </p>
        </div>
      </div>

      {/* Table */}
      <div className="bg-slate-800 rounded-lg border border-slate-700">
        <div className="grid grid-cols-[1fr_200px_80px] px-4 py-2 border-b border-slate-700 text-xs text-slate-500 uppercase tracking-wider">
          <span>Entity</span>
          <span>Score</span>
          <span className="text-right">Signals</span>
        </div>

        <div className="divide-y divide-slate-700">
          {scores.length === 0 ? (
            <p className="px-4 py-6 text-sm text-slate-500 text-center">No trust scores recorded</p>
          ) : (
            scores.map((s: any, i: number) => (
              <div key={s.entity_id || i} className="grid grid-cols-[1fr_200px_80px] px-4 py-2.5 items-center">
                <span className="text-sm text-white truncate">{s.entity_id || s.entity || s.name}</span>
                <TrustBar score={s.score || 0} />
                <span className="text-sm text-slate-400 text-right">{s.total_signals ?? s.signals ?? 0}</span>
              </div>
            ))
          )}
        </div>
      </div>
    </div>
  );
}
