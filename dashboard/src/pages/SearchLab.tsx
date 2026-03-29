import { useState } from 'react';
import { searchMemories } from '../lib/api';
import { Search } from 'lucide-react';

export default function SearchLab() {
  const [query, setQuery] = useState('');
  const [results, setResults] = useState<any>(null);
  const [loading, setLoading] = useState(false);

  const handleSearch = async () => {
    if (!query.trim()) return;
    setLoading(true);
    try {
      const data = await searchMemories(query, 10);
      setResults(data);
    } catch (e) {
      console.error(e);
    }
    setLoading(false);
  };

  return (
    <div>
      <h2 className="text-xl font-semibold text-white mb-4">Search Lab</h2>

      {/* Search bar */}
      <div className="flex gap-2 mb-6">
        <div className="flex-1 relative">
          <Search className="absolute left-3 top-2.5 text-slate-500" size={16} />
          <input
            className="w-full bg-slate-800 border border-slate-700 rounded-lg pl-10 pr-4 py-2 text-sm text-white placeholder-slate-500 focus:border-blue-500 focus:outline-none"
            placeholder="Enter a recall query..."
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={(e) => e.key === 'Enter' && handleSearch()}
          />
        </div>
        <button
          onClick={handleSearch}
          disabled={loading}
          className="px-4 py-2 bg-blue-600 text-white text-sm rounded-lg hover:bg-blue-700 disabled:opacity-50"
        >
          {loading ? 'Searching...' : 'Recall'}
        </button>
      </div>

      {/* Metadata */}
      {results && (
        <div className="flex gap-4 mb-4 text-xs text-slate-400">
          <span>Mode: <span className="text-blue-400">{results.retrieval_mode || 'standard'}</span></span>
          <span>Type: <span className="text-blue-400">{results.query_type || '-'}</span></span>
          <span>Results: <span className="text-white">{results.count || 0}</span></span>
          {results.retrieval_time_ms && (
            <span>Time: <span className="text-white">{results.retrieval_time_ms}ms</span></span>
          )}
          <span>Semantic: <span className={results.has_semantic ? 'text-green-400' : 'text-red-400'}>
            {results.has_semantic ? 'yes' : 'no'}
          </span></span>
        </div>
      )}

      {/* Results */}
      {results?.results && (
        <div className="bg-slate-800 rounded-lg border border-slate-700 divide-y divide-slate-700">
          {results.results.map((r: any, i: number) => (
            <div key={i} className="px-4 py-3">
              <div className="flex items-start gap-3">
                <span className="text-xs font-mono text-blue-400 mt-0.5 w-12 text-right shrink-0">
                  {r.score?.toFixed(4)}
                </span>
                <div className="flex-1 min-w-0">
                  <p className="text-sm text-white">{r.content}</p>
                  <div className="flex gap-3 mt-1 flex-wrap">
                    <span className="text-xs text-slate-500">{r.fact_id?.slice(0, 8)}</span>
                    <span className="text-xs text-slate-500">{r.fact_type}</span>
                    {r.channel_scores && Object.entries(r.channel_scores).map(([k, v]: any) => (
                      <span key={k} className="text-xs text-slate-600">
                        {k}={typeof v === 'number' ? v.toFixed(3) : v}
                      </span>
                    ))}
                  </div>
                </div>
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
