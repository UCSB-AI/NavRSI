"""Explicit optimizer route binding; credentials stay in their existing locations."""
def environment(environ, settings):
    vertex=settings.get('vertex')
    if not vertex:
        return dict(environ)
    if settings.get('model') != 'claude-opus-5-5' or not vertex.get('project') or not vertex.get('location'):
        raise ValueError('Explicit Opus 5.5 Vertex identity required')
    result={k:v for k,v in environ.items() if not k.startswith(('CLAUDE','ANTHROPIC'))}
    result.update(CLAUDE_CODE_USE_VERTEX='1',ANTHROPIC_VERTEX_PROJECT_ID=vertex['project'],
                  CLOUD_ML_REGION=vertex['location'],CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC='1',
                  MAX_THINKING_TOKENS='0')
    return result
