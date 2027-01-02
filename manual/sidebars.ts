import type {SidebarsConfig} from '@docusaurus/plugin-content-docs';

const sidebars: SidebarsConfig = {
  manualSidebar: [
    'intro',
    {
      type: 'category',
      label: 'Getting Started',
      items: [
        'getting-started/introduction',
        'getting-started/quickstart',
        'getting-started/installation',
        'getting-started/hardware',
        'getting-started/dashboard',
        {
          type: 'category',
          label: 'Installation Guides',
          items: [
            'getting-started/install-guide-compose',
            'getting-started/install-guide-k8s',
            'getting-started/rule-runner',
          ],
        },
      ],
    },
    {
      type: 'category',
      label: 'Concepts',
      items: [
        'concepts/interpretability',
        'concepts/steering',
        'concepts/monitoring',
        'concepts/jlens',
        'concepts/architecture',
      ],
    },
    {
      type: 'category',
      label: 'Core Features',
      items: [
        'features/model-management',
        'features/sae-management',
        'features/feature-steering',
        'features/probe-monitoring',
        'features/probe-monitors',
        'features/nonlinear-probes',
        'features/barrier-steering',
        'features/jlens-lenses',
        'features/jlens-watchlists',
        'features/jlens-intervention-profiles',
        'features/telemetry-export',
        'features/profiles',
        'features/clusters',
        'features/circuits',
        'features/mcp-circuits',
        'features/agent-endpoints',
        'features/approvals',
      ],
    },
    {
      type: 'category',
      label: 'Tutorials',
      items: [
        'tutorials/steering-gemma',
        'tutorials/open-webui',
        'tutorials/claude-code',
        'tutorials/codex',
        'tutorials/python-scripting',
      ],
    },
    {
      type: 'category',
      label: 'API Reference',
      items: [
        'api/overview',
        'api/openai-compatible',
        'api/batches',
        'api/models',
        'api/saes',
        'api/monitoring',
        'api/profiles',
        'api/websockets',
        'api/management-api',
        'api/weights',
        'api/weights-checkpoints',
      ],
    },
    {
      type: 'category',
      label: 'Reference',
      items: [
        'reference/configuration',
        'reference/error-codes',
      ],
    },
    'troubleshooting',
  ],
};

export default sidebars;
