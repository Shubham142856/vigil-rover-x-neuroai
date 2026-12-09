import React from 'react';

interface SynapseLogoProps {
  className?: string;
}

export const SynapseLogo: React.FC<SynapseLogoProps> = ({ className = '' }) => {
  return (
    <div className={`inline-flex items-center gap-2.5 select-none ${className}`}>
      {/* Custom Geometric Synaptic Connectome Emblem */}
      <svg
        width="26"
        height="26"
        viewBox="0 0 28 28"
        fill="none"
        xmlns="http://www.w3.org/2000/svg"
        aria-hidden="true"
        className="shrink-0"
      >
        <rect
          x="1"
          y="1"
          width="26"
          height="26"
          rx="4"
          fill="#07121e"
          stroke="#0ea5e9"
          strokeOpacity="0.45"
        />
        {/* Synaptic pathways */}
        <path
          d="M7 9.5C11 9.5 12 14 14 14C16 14 17 9.5 21 9.5"
          stroke="#22d3ee"
          strokeWidth="1.5"
          strokeLinecap="round"
        />
        <path
          d="M7 18.5C11 18.5 12 14 14 14C16 14 17 18.5 21 18.5"
          stroke="#818cf8"
          strokeWidth="1.5"
          strokeLinecap="round"
        />
        <path
          d="M14 6.5V21.5"
          stroke="#2dd4bf"
          strokeWidth="1.2"
          strokeOpacity="0.65"
          strokeLinecap="round"
        />
        {/* Anatomical nodes */}
        <circle cx="7" cy="9.5" r="2" fill="#22d3ee" />
        <circle cx="21" cy="9.5" r="2" fill="#e879f9" />
        <circle cx="7" cy="18.5" r="2" fill="#818cf8" />
        <circle cx="21" cy="18.5" r="2" fill="#2dd4bf" />
        <circle cx="14" cy="14" r="2.7" fill="#38bdf8" />
        <circle cx="14" cy="14" r="1.2" fill="#e0f2fe" />
      </svg>

      {/* Stylized SYNAPSE/ Wordmark */}
      <span className="font-display text-[15px] font-bold tracking-[0.14em] text-white inline-flex items-center">
        SYNAPSE
        <span className="ml-0.5 inline-block -skew-x-12 text-cyan-400 font-extrabold">/</span>
      </span>
    </div>
  );
};
