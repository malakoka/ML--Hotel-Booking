import { Component, type ReactNode } from "react";

// A crash inside one feature must never take down the shell or other features.
export class FeatureBoundary extends Component<{ children: ReactNode; name: string }, { error: Error | null }> {
  state = { error: null as Error | null };

  static getDerivedStateFromError(error: Error) {
    return { error };
  }

  render() {
    if (!this.state.error) return this.props.children;
    return (
      <div className="glass mx-auto mt-16 max-w-lg rounded-2xl p-8 text-center">
        <h2 className="text-lg font-semibold">The {this.props.name} module hit an error</h2>
        <p className="mt-2 text-sm text-muted">{this.state.error.message}</p>
        <button
          onClick={() => this.setState({ error: null })}
          className="mt-5 rounded-lg bg-accent/20 px-4 py-2 text-sm font-medium text-accent hover:bg-accent/30"
        >
          Try again
        </button>
      </div>
    );
  }
}
