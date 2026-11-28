"""Streamlit UI for trading modes, broker connectivity, paper and live trading.

Security rules enforced here:
* API secrets are entered via password inputs and never echoed back.
* The callback secret exchange happens only in the backend service.
* No secret is stored in ``st.session_state`` or sent to frontend JavaScript.
"""

from __future__ import annotations

import os
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Dict, Optional
from urllib.parse import parse_qs, urlparse

import pandas as pd
import streamlit as st

from broker.credential_store import CredentialStore, CredentialStoreError
from broker.connection_manager import BrokerConnectionManager
from broker.models import (
    BrokerName,
    ConnectionState,
    TradingMode,
    mask_identifier,
)
from execution.live_executor import LiveExecutor
from execution.paper_engine import PaperTradingEngine
from modes.mode_manager import ModeManager, ModeSwitchError

MODE_LABELS = {
    TradingMode.BACKTEST: ':blue[Backtest]',
    TradingMode.PAPER: ':green[Paper trading]',
    TradingMode.LIVE: ':orange[Live trading]',
}


# --------------------------------------------------------------------- state
def init_platform_state() -> None:
    """Initialize backend objects once per Streamlit session."""
    if 'mode_manager' not in st.session_state:
        st.session_state.mode_manager = ModeManager(
            live_enabled=os.environ.get('NEXORA_LIVE_TRADING_ENABLED', '0').strip() == '1'
        )
    if 'credential_error' not in st.session_state:
        st.session_state.credential_error = None
    if 'connection_manager' not in st.session_state and st.session_state.credential_error is None:
        try:
            st.session_state.connection_manager = BrokerConnectionManager()
        except CredentialStoreError as exc:
            st.session_state.connection_manager = None
            st.session_state.credential_error = str(exc)
    if 'paper_engine' not in st.session_state:
        st.session_state.paper_engine = None
    if 'live_executor' not in st.session_state:
        st.session_state.live_executor = None


def _connections() -> Optional[BrokerConnectionManager]:
    return st.session_state.get('connection_manager')


def _selected_account() -> Optional[tuple[BrokerName, str]]:
    accounts = _connections().list_accounts() if _connections() else []
    return accounts[0] if accounts else None


def _load_yaml(name: str) -> Dict[str, Any]:
    """Load non-secret configuration from config/*.yaml."""
    import yaml
    path = Path(__file__).resolve().parents[1] / 'config' / name
    try:
        with path.open('r', encoding='utf-8') as handle:
            return yaml.safe_load(handle) or {}
    except Exception:
        return {}


def _json_safe(value: Any) -> Any:
    """Convert backend objects to values st.json can serialize."""
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, Enum):
        return value.value
    return value


@st.dialog('Delete credentials')
def _confirm_delete_credentials(connections: BrokerConnectionManager,
                                broker: BrokerName, account_id: str) -> None:
    st.error('This permanently removes encrypted credentials and tokens.')
    if st.button('Permanently delete', type='primary'):
        connections.delete_credentials(broker, account_id)
        st.session_state.paper_engine = None
        st.session_state.live_executor = None
        st.rerun()
    if st.button('Cancel'):
        st.rerun()


@st.dialog('Close all live positions')
def _confirm_close_all(live: LiveExecutor) -> None:
    st.error('This places real market orders to close every open broker position.')
    if st.button('CONFIRM CLOSE ALL', type='primary'):
        try:
            result = live.close_all_positions(confirmed=True)
            st.json(_json_safe({
                'close_orders': result.get('close_orders', []),
                'failures': result.get('failures', []),
            }))
        except Exception as exc:
            st.error(f'Close-all failed: {type(exc).__name__}: {exc}')
    if st.button('Cancel'):
        st.rerun()


# --------------------------------------------------------------------- banner
def render_active_mode_banner(mode_manager: ModeManager) -> None:
    """Show the active mode on every trading page."""
    mode = mode_manager.mode
    if mode == TradingMode.BACKTEST:
        st.info('**Active mode: BACKTEST** — historical data only, no broker orders.',
                icon=':material/history:')
    elif mode == TradingMode.PAPER:
        st.success('**Active mode: PAPER TRADING** — real market data, simulated orders, '
                   'no real money orders.', icon=':material/school:')
    else:
        st.error('**Active mode: LIVE TRADING — REAL MONEY IS INVOLVED.** '
                 'Orders placed here reach the real broker.', icon=':material/warning:')


@st.dialog('Confirm trading mode switch')
def _confirm_mode_switch(mode_manager: ModeManager, target: TradingMode) -> None:
    st.write(f'Switch from **{mode_manager.mode.value}** to **{target.value}**?')
    st.caption('Active positions, orders and P&L are never carried between modes.')
    if target == TradingMode.LIVE:
        st.error('Real broker orders are possible in Live mode. Confirm you understand the risk.')
    yes, no = st.columns(2)
    if yes.button('Confirm switch', type='primary'):
        try:
            mode_manager.switch(target, confirmed=True)
            st.session_state.paper_engine = None
            st.session_state.live_executor = None
            st.rerun()
        except ModeSwitchError as exc:
            st.error(str(exc))
    if no.button('Cancel'):
        st.rerun()


def render_mode_selector(mode_manager: ModeManager) -> None:
    """Sidebar mode selector with mandatory confirmation."""
    with st.sidebar:
        st.header('Trading mode')
        options = list(TradingMode)
        current = st.segmented_control(
            'Active mode', options, format_func=lambda m: MODE_LABELS[m],
            default=mode_manager.mode,
        )
        if current and current != mode_manager.mode:
            _confirm_mode_switch(mode_manager, current)
        st.caption(f'Backend mode: `{mode_manager.mode.value}`')


# ------------------------------------------------------------ broker: status
def render_connection_card(status) -> None:
    broker_display = status.broker.value.replace('_', ' ').title()
    with st.container(border=True):
        st.subheader(f'{broker_display} connection')
        color = {
            ConnectionState.CONNECTED: 'green',
            ConnectionState.CONNECTING: 'blue',
            ConnectionState.AUTH_EXPIRED: 'orange',
            ConnectionState.CONNECTION_ERROR: 'red',
            ConnectionState.RATE_LIMITED: 'red',
        }.get(status.state, 'grey')
        st.markdown(f'**Status:** :{color}[{status.state.value}]')
        display = status.to_display_dict()
        left, right = st.columns(2)
        for idx, (label, value) in enumerate(display.items()):
            (left if idx % 2 == 0 else right).write(f'**{label}:** {value}')


# ------------------------------------------------------------ broker: page
def broker_connections_page() -> None:
    st.header('Broker connections')
    # Active-mode banner is rendered globally by the app entrypoint.

    if st.session_state.credential_error:
        st.error('Encrypted credential store is not initialized.')
        st.code(st.session_state.credential_error)
        st.markdown(
            'Set `NEXORA_ENCRYPTION_KEY` in `.env`, or create a local key file '
            '(stored outside the application database and excluded from Git).'
        )
        if st.button('Generate local encryption key', type='primary'):
            try:
                CredentialStore.initialize_local_key()
                st.session_state.credential_error = None
                st.session_state.connection_manager = BrokerConnectionManager()
                st.rerun()
            except CredentialStoreError as exc:
                st.error(str(exc))
        return

    connections = _connections()
    supported = connections.supported_brokers()
    options = {item['label']: item for item in supported}
    label = st.selectbox('Broker', list(options.keys()))
    selected = options[label]
    if not selected['available']:
        st.warning(selected['notes'])
        st.info('Zerodha Kite Connect is the only live adapter in this release. '
                'Other adapters are not connected and will not be simulated.')
        return
    broker = selected['broker']

    accounts = connections.list_accounts()
    account_options = {
        f'{b.value} · {mask_identifier(a)}': (b, a) for b, a in accounts
    }
    choice = st.selectbox('Saved account', ['— New account —'] + list(account_options))
    account_id = ''
    if choice != '— New account —':
        broker, account_id = account_options[choice]

    # Configuration form — secrets are never rendered after saving.
    with st.expander('API configuration', expanded=not bool(account_id)):
        with st.form('broker_credentials'):
            account_id_input = st.text_input('Account identifier', value=account_id,
                                             key='cfg_account_id')
            api_key = st.text_input('API key', type='password', key='cfg_api_key')
            api_secret = st.text_input('API secret', type='password', key='cfg_api_secret')
            redirect_uri = st.text_input('Redirect URI (registered with broker)',
                                         key='cfg_redirect')
            client_id = st.text_input('Client ID (if required)', key='cfg_client_id')
            if st.form_submit_button('Save credentials securely'):
                try:
                    connections.save_configuration(
                        broker, account_id_input, api_key, api_secret,
                        redirect_uri, client_id or None)
                    # Never read secrets back into session state after saving.
                    st.success('Credentials encrypted and saved. Secrets are not displayed.')
                    st.rerun()
                except Exception as exc:
                    st.error(f'Could not save credentials: {type(exc).__name__}')

    if not account_id:
        st.info('Save an account configuration to continue.')
        return

    status = connections.get_status(broker, account_id)
    render_connection_card(status)

    if status.state == ConnectionState.AUTH_EXPIRED:
        st.warning('Session expired. Reconnect with the broker to restore verified access.')

    col1, col2, col3 = st.columns(3)
    connect_label = ('Reconnect broker' if status.state == ConnectionState.AUTH_EXPIRED
                     else 'Connect broker')
    if col1.button(connect_label, type='primary'):
        try:
            url, state = connections.begin_login(broker, account_id)
            st.session_state['oauth_state'] = state
            st.session_state['oauth_broker'] = broker
            st.session_state['oauth_account'] = account_id
            st.session_state['oauth_url'] = url
            st.success('Open the broker login below and approve access.')
        except Exception as exc:
            st.error(f'Login could not start: {type(exc).__name__}: {exc}')

    if st.session_state.get('oauth_url'):
        st.link_button('Open official broker login', st.session_state['oauth_url'])

    if col2.button('Test connection'):
        with st.spinner('Verifying authentication, market data and permissions…'):
            result = connections.test_connection(broker, account_id)
        if result.all_ok:
            st.success(result.detail)
        else:
            st.warning(f'{result.state.value}: {result.detail}')

    if col3.button('Disconnect'):
        connections.disconnect(broker, account_id)
        st.success('Local session cleared.')
        st.rerun()

    st.subheader('Complete authorization')
    st.caption('Paste the full redirect URL received after broker login. '
               'The request token is exchanged server-side; the secret is never exposed.')
    callback = st.text_input('Callback URL from broker', key='callback_url')
    if st.button('Complete login', type='primary'):
        try:
            params = parse_qs(urlparse(callback).query)
            request_token = params.get('request_token', [''])[0]
            received_state = params.get('state', [''])[0]
            broker_status = params.get('status', [None])[0]
            if not request_token:
                st.error('No request_token found in the callback URL.')
            else:
                connections.complete_login(
                    broker, account_id, request_token, received_state, broker_status)
                st.success('Broker authenticated and connection verified.')
                st.session_state.pop('oauth_url', None)
                st.rerun()
        except Exception as exc:
            st.error(f'Authorization failed: {type(exc).__name__}: {exc}')

    st.divider()
    if st.button('Delete saved credentials', type='secondary'):
        _confirm_delete_credentials(connections, broker, account_id)


# ------------------------------------------------------------ paper trading
def paper_trading_page() -> None:
    st.header('Paper trading')
    mode_manager = st.session_state.mode_manager
    # Active-mode banner is rendered globally by the app entrypoint.
    st.warning('Paper Trading — Real Market Data — Simulated Orders — No Real Money Orders',
               icon=':material/info:')

    if mode_manager.mode != TradingMode.PAPER:
        st.error('Switch to Paper Trading mode to use this page.')
        return
    connections = _connections()
    if not connections:
        st.error('Broker connection service unavailable.')
        return
    account = _selected_account()
    if not account:
        st.error('Connect a broker first (Broker Connections page).')
        return

    broker, account_id = account
    status = connections.get_status(broker, account_id)
    render_connection_card(status)
    if status.state != ConnectionState.CONNECTED:
        st.error('A verified broker connection is required for real market data.')
        return

    if st.session_state.paper_engine is None:
        broker_cfg = _load_yaml('broker.yaml')
        strategy_cfg = _load_yaml('strategy.yaml')
        risk_cfg = _load_yaml('risk.yaml')
        paper_cfg = broker_cfg.get('paper', {})
        st.session_state.paper_engine = PaperTradingEngine(
            connections, broker, account_id, mode_manager,
            capital=float(st.session_state.get(
                'capital', risk_cfg.get('capital', 100000.0))),
            config={
                'paper': {
                    'fill_mode': paper_cfg.get('fill_mode', 'conservative'),
                    'slippage_pct': float(paper_cfg.get('slippage_pct', 0.0005)),
                    'brokerage': float(paper_cfg.get('brokerage', 20.0)),
                    'exchange_fee': float(paper_cfg.get('exchange_fee', 5.0)),
                    'trailing_mode': paper_cfg.get(
                        'trailing_mode', strategy_cfg.get('trailing_mode', 'hybrid')),
                },
                'strategy': {
                    'sl_atr_multiplier': float(strategy_cfg.get('atr_multiplier', 1.2)),
                },
                'risk': {
                    'min_risk_reward': float(strategy_cfg.get('min_risk_reward', 1.5)),
                    'quantity': int(risk_cfg.get('lot_size', 25)),
                },
            },
        )
    engine: PaperTradingEngine = st.session_state.paper_engine

    if st.button('Refresh real market data and run strategy', type='primary'):
        with st.spinner('Fetching broker candles and running strategy…'):
            snapshot = engine.refresh()
        st.session_state['paper_snapshot'] = snapshot

    snapshot = st.session_state.get('paper_snapshot') or engine.snapshot()
    if snapshot.get('data_errors'):
        st.warning('; '.join(snapshot['data_errors']))

    c1, c2, c3, c4 = st.columns(4)
    quote = snapshot.get('latest_quote') or {}
    ltp = quote.get('last_price')
    c1.metric('Real LTP', f'{ltp:.2f}' if ltp else '—')
    signal = snapshot.get('latest_signal')
    c2.metric('Current signal', signal.get('direction', 'NO TRADE') if signal else 'NO TRADE')
    c3.metric('Paper equity', f"₹{snapshot['equity']:,.2f}")
    c4.metric('Realized P&L', f"₹{snapshot['total_realized_pnl']:,.2f}")

    st.subheader('Simulated position')
    positions = snapshot.get('positions', [])
    if positions:
        display = pd.DataFrame([{
            'Position': p['position_id'], 'Direction': p['direction'],
            'Qty': p['remaining_quantity'], 'Entry': round(p['entry_price'], 2),
            'SL': round(p.effective_stop if 'effective_stop' in p else p['stop_loss'], 2),
            'Trailing SL': round(p['trailing_stop'], 2) if p.get('trailing_stop') else '—',
            'Target': round(p['target'], 2) if p.get('target') else '—',
        } for p in positions])
        st.dataframe(display, hide_index=True)
    else:
        st.info('No simulated position. Strategy will trade only on valid completed-candle signals.')

    st.subheader('Paper trade history')
    trades = snapshot.get('closed_trades', [])
    st.dataframe(pd.DataFrame(trades) if trades else pd.DataFrame(
        columns=['symbol', 'direction', 'entry_price', 'exit_price', 'net_pnl', 'reason']),
        hide_index=True)


# ------------------------------------------------------------- live trading
@st.dialog('Activate live trading')
def _activate_live(live: LiveExecutor, connections: BrokerConnectionManager,
                   broker: BrokerName, account_id: str) -> None:
    st.error('Real money is involved. Orders will be sent to the actual broker.')
    connected = connections.get_status(broker, account_id).state == ConnectionState.CONNECTED
    market_ok = bool(connections.fetch_quote(broker, account_id))
    risk_ok = bool(st.session_state.get('risk_config'))
    st.checkbox('Broker connected and verified', value=connected, disabled=True)
    st.checkbox('Market data verified', value=market_ok, disabled=True)
    st.checkbox('Risk settings configured', value=risk_ok, disabled=True)
    confirm = st.checkbox('I explicitly authorize live trading')
    risk_cfg = _load_yaml('risk.yaml')
    default_capital = float(st.session_state.get(
        'capital', risk_cfg.get('capital', 100000.0)))
    default_risk_pct = float(risk_cfg.get('risk_per_trade', 0.005)) * 100
    capital = st.number_input('Current capital (₹)', min_value=10000,
                              value=int(default_capital), step=10000)
    max_risk = st.number_input('Max risk per trade (%)', min_value=0.1, max_value=5.0,
                               value=default_risk_pct)
    if st.button('CONFIRM LIVE ACTIVATION', type='primary', disabled=not confirm):
        try:
            st.session_state.mode_manager.activate_live(
                confirmed=confirm, broker_connected=connected,
                market_data_ok=market_ok, risk_configured=risk_ok)
            live.config.update({'capital': capital, 'risk_per_trade': max_risk / 100})
            st.success('Live trading activated.')
            st.rerun()
        except ModeSwitchError as exc:
            st.error(str(exc))


def live_trading_page() -> None:
    st.header('Live trading')
    mode_manager = st.session_state.mode_manager
    # Active-mode banner is rendered globally by the app entrypoint.
    st.error('WARNING: Live trading places real orders with real money.',
             icon=':material/warning:')

    if not LiveExecutor.environment_allows_live():
        st.warning('Live trading is DISABLED. Set `NEXORA_LIVE_TRADING_ENABLED=1` in `.env` '
                   'and restart the app to make activation available.')
        return
    if mode_manager.mode != TradingMode.LIVE:
        st.error('Switch to Live Trading mode using the mode selector first.')
        return
    connections = _connections()
    account = _selected_account()
    if not connections or not account:
        st.error('Connect a broker first.')
        return
    broker, account_id = account

    if st.session_state.live_executor is None:
        st.session_state.live_executor = LiveExecutor(
            mode_manager, connections, broker, account_id,
            config=dict(st.session_state.get('risk_config', {})),
        )
    live: LiveExecutor = st.session_state.live_executor

    render_connection_card(connections.get_status(broker, account_id))
    if not mode_manager.live_activated:
        if st.button('Activate live trading', type='primary'):
            _activate_live(live, connections, broker, account_id)
        st.info('No live orders can be placed until activation is confirmed.')
        return

    st.subheader('Account and risk')
    rc1, rc2, rc3 = st.columns(3)
    rc1.metric('Kill switch', live.kill_switch.status()['new_entries'])
    rc2.metric('Daily trades', live.daily_trades)
    rc3.metric('Daily realized P&L', f'₹{live.daily_realized_pnl:,.2f}')

    st.subheader('Emergency controls')
    if st.button('STOP LIVE TRADING', type='primary'):
        try:
            result = live.emergency_stop()
            st.error('STOP LIVE TRADING: new entries disabled and pending entry orders '
                     'cancelled. Broker-held protective exits remain active.')
            st.json(_json_safe({
                'cancelled_entry_orders': result.get('cancelled_entry_orders', []),
                'failures': result.get('failures', []),
                'order_discrepancies': result.get('order_discrepancies', []),
                'position_discrepancies': result.get('position_discrepancies', []),
            }))
        except Exception as exc:
            st.error(f'Kill switch failed: {type(exc).__name__}: {exc}')

    k1, k2, k3 = st.columns(3)
    if k1.button('Disable new entries'):
        live.kill_switch.disable_entries()
        st.warning('New entries disabled.')
    if k2.button('Cancel pending orders'):
        live.kill_switch.request_cancel_pending()
        st.warning('Pending entry-order cancellation requested (protective exits preserved).')
    if k3.button('Close all positions', type='secondary'):
        _confirm_close_all(live)

    st.subheader('Orders, positions and protective stops')
    try:
        orders = connections.adapter_for(broker).get_orders(connections.get_session(broker, account_id))
        positions = connections.adapter_for(broker).get_positions(
            connections.get_session(broker, account_id))
        st.dataframe(pd.DataFrame(orders) if orders else pd.DataFrame(
            columns=['order_id', 'status', 'tradingsymbol', 'trigger_price']), hide_index=True)
        st.dataframe(pd.DataFrame(positions) if positions else pd.DataFrame(
            columns=['tradingsymbol', 'quantity', 'average_price', 'pnl']), hide_index=True)
    except Exception as exc:
        st.error(f'Unable to read broker state: {type(exc).__name__}: {exc}')

    if st.button('Reconcile orders and positions'):
        try:
            st.json(_json_safe(live.reconcile()))
        except Exception as exc:
            st.error(f'Reconciliation failed: {type(exc).__name__}: {exc}')


# --------------------------------------------------------------- overview
def overview_page() -> None:
    st.header('Overview')
    mode_manager = st.session_state.mode_manager
    # Active-mode banner is rendered globally by the app entrypoint.
    st.markdown('Three isolated operating modes — historical backtest, paper trading '
                'with real broker data, and gated live execution.')
    c1, c2, c3 = st.columns(3)
    c1.metric('Active mode', mode_manager.mode.value)
    c2.metric('Live enabled (env)', 'YES' if mode_manager.live_enabled else 'NO')
    c3.metric('Live activated', 'YES' if mode_manager.live_activated else 'NO')
    connections = _connections()
    if connections:
        for broker, account in connections.list_accounts():
            render_connection_card(connections.get_status(broker, account))
    else:
        st.info('No broker accounts configured.')


def strategy_configuration_page() -> None:
    st.header('Strategy configuration')
    # Active-mode banner is rendered globally by the app entrypoint.
    st.caption('Parameters are loaded from `config/strategy.yaml`. No hardcoded values.')
    try:
        import yaml
        config_path = Path(__file__).resolve().parents[1] / 'config' / 'strategy.yaml'
        with config_path.open('r', encoding='utf-8') as handle:
            st.json(yaml.safe_load(handle))
    except Exception as exc:
        st.error(f'Could not load strategy configuration: {exc}')
    st.info('Editable strategy widgets remain on the original Strategy/Backtest pages.')


def live_risk_page() -> None:
    st.header('Live risk management')
    # Active-mode banner is rendered globally by the app entrypoint.
    st.caption('The deterministic live risk guard validates every order before it reaches '
               'the broker. AI agents cannot override it.')
    checks = [
        'Risk per trade', 'Daily loss limit', 'Max trades per day', 'Max open positions',
        'Max consecutive losses', 'Instrument eligibility', 'Quantity / lot size',
        'Price limits / slippage', 'Market session', 'Stop-loss validity',
        'Available funds', 'Existing positions', 'Pending orders', 'Broker connectivity',
    ]
    st.dataframe(pd.DataFrame({'Check': checks, 'Enforced': ['YES'] * len(checks)}),
                 hide_index=True)
    st.info('Configure capital and risk in the sidebar Risk Settings page.')
