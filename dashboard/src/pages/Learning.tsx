import { useEffect, useState } from 'react';
import { getLearningStatus, getLearningPatterns } from '../lib/api';
import { Brain } from 'lucide-react';

const PHASE_THRESHOLDS = { baseline: 0, heuristic: 20, ml: 200 };

function PhaseIndicator({ phase, signalCount }: { phase: string; signalCount: number }) {
  const phases = ['baseline', 'heuristic', 'ml'];
  const currentIdx = phases.indexOf(phase);

  return (
    <div className="bg-slate-800 rounded-lg border border-slate-700 p-4 mb-4">
      <h3 className="text-sm font-medium text-white mb-3">Ranking Phase</h3>
      <div className="flex items-center gap-1 mb-3">
        {phases.map((p, i) => (
          <div key={p} className="flex-1">
            <div className={`h-2 rounded-full ${i <= currentIdx ? 'bg-blue-500' : 'bg-slate-700'}`} />
            <div className="flex justify-between mt-1">
              <span className={`text-xs ${i === currentIdx ? 'text-blue-400 font-medium' : 'text-slate-500'}`}>
                {p}
              </span>
              {i < phases.length - 1 && (
                <span className="text-xs text-slate-600">
                  {PHASE_THRESHOLDS[phases[i + 1] as keyof typeof PHASE_THRESHOLDS]}
                </span>
              )}
            </div>
          </div>
        ))}
      </div>
      <p className="text-xs text-slate-400">
        {signalCount} signals collected
        {phase !== 'ml' && (
          <> - need {PHASE_THRESHOLDS[phases[currentIdx + 1] as keyof typeof PHASE_THRESHOLDS] - signalCount} more for next phase</>
        )}
      </p>
    </div>
  );
}

export default function Learning() {
  const [status, setStatus] = useState<any>(null);
  const [patterns, setPatterns] = useState<any[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  useEffect(() => {
    setLoading(true);
    Promise.all([
      getLearningStatus().catch(() => null),
      getLearningPatterns().catch(() => ({ patterns: [] })),
    ])
      .then(([s, p]) => {
        setStatus(s);
        setPatterns(p?.patterns || p || []);
      })
      .catch((e) => setError(e.message))
      .finally(() => setLoading(false));
  }, []);

  if (loading) {
    return (
      <div>
        <h2 className="text-xl font-semibold text-white mb-4">Learning</h2>
        <p className="text-sm text-slate-400">Loading...</p>
      </div>
    );
  }

  return (
    <div>
      <div className="flex items-center gap-2 mb-4">
        <Brain size={20} className="text-slate-400" />
        <h2 className="text-xl font-semibold text-white">Learning</h2>
      </div>

      {error && (
        <div className="bg-red-500/10 border border-red-500/30 rounded-lg p-3 mb-4">
          <p className="text-sm text-red-400">{error}</p>
        </div>
      )}

      {/* Phase indicator */}
      {status && (
        <PhaseIndicator
          phase={status.ranking_phase || 'baseline'}
          signalCount={status.signal_count || 0}
        />
      )}

      {/* Status cards */}
      {status && (
        <div className="grid grid-cols-2 md:grid-cols-4 gap-3 mb-6">
          <div className="bg-slate-800 rounded-lg border border-slate-700 p-3">
            <p className="text-xs text-slate-500">Phase</p>
            <p className="text-sm font-medium text-white mt-1">{status.ranking_phase || 'baseline'}</p>
          </div>
          <div className="bg-slate-800 rounded-lg border border-slate-700 p-3">
            <p className="text-xs text-slate-500">Signals</p>
            <p className="text-sm font-medium text-white mt-1">{status.signal_count ?? 0}</p>
          </div>
          <div className="bg-slate-800 rounded-lg border border-slate-700 p-3">
            <p className="text-xs text-slate-500">Patterns</p>
            <p className="text-sm font-medium text-white mt-1">{patterns.length}</p>
          </div>
          <div className="bg-slate-800 rounded-lg border border-slate-700 p-3">
            <p className="text-xs text-slate-500">Model Updated</p>
            <p className="text-sm font-medium text-white mt-1">{status.last_updated?.slice(0, 10) || '-'}</p>
          </div>
        </div>
      )}

      {/* Behavioral patterns table */}
      <div className="bg-slate-800 rounded-lg border border-slate-700">
        <div className="px-4 py-3 border-b border-slate-700">
          <h3 className="text-sm font-medium text-white">Behavioral Patterns</h3>
        </div>

        {/* Header */}
        <div className="grid grid-cols-[100px_1fr_1fr_80px_80px] px-4 py-2 border-b border-slate-700 text-xs text-slate-500 uppercase tracking-wider">
          <span>Type</span>
          <span>Key</span>
          <span>Value</span>
          <span className="text-right">Confidence</span>
          <span className="text-right">Count</span>
        </div>

        <div className="divide-y divide-slate-700">
          {patterns.length === 0 ? (
            <p className="px-4 py-6 text-sm text-slate-500 text-center">No patterns detected yet</p>
          ) : (
            patterns.map((p: any, i: number) => (
              <div key={i} className="grid grid-cols-[100px_1fr_1fr_80px_80px] px-4 py-2.5 items-center">
                <span className="px-2 py-0.5 rounded text-xs text-blue-400 bg-blue-400/10 w-fit">
                  {p.pattern_type || p.type}
                </span>
                <span className="text-sm text-slate-300 truncate">{p.key}</span>
                <span className="text-sm text-white truncate">{p.value}</span>
                <span className={`text-sm text-right ${
                  (p.confidence || 0) >= 0.7 ? 'text-green-400' :
                  (p.confidence || 0) >= 0.3 ? 'text-amber-400' : 'text-red-400'
                }`}>
                  {((p.confidence || 0) * 100).toFixed(0)}%
                </span>
                <span className="text-sm text-slate-400 text-right">{p.observation_count || p.count || 0}</span>
              </div>
            ))
          )}
        </div>
      </div>
    </div>
  );
}
